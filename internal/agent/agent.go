package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"roze/internal/ollama"
)

const defaultMaxSteps = 8
const malformedRetryLimit = 3

type ApprovalRequest struct {
	Tool     string
	Summary  string
	Decision chan bool
}

type ApprovalFunc func(context.Context, *ApprovalRequest) (bool, error)
type EventFunc func(Event)

type Event struct {
	Kind    string
	Tool    string
	Summary string
}

type chatClient interface {
	Chat(context.Context, ollama.ChatRequest) (ollama.ChatResponse, error)
}

type Agent struct {
	client    chatClient
	cwd       string
	approve   ApprovalFunc
	report    EventFunc
	maxSteps  int
	readFiles map[string]struct{}
}

type RunResult struct {
	Answer string
}

type decision struct {
	Thought string          `json:"thought"`
	Action  string          `json:"action"`
	Tool    string          `json:"tool,omitempty"`
	Args    json.RawMessage `json:"args,omitempty"`
	Final   string          `json:"final,omitempty"`
}

var supportedTools = map[string]struct{}{
	"list_files": {},
	"read_file":  {},
	"write_file": {},
	"shell":      {},
}

func New(client chatClient, cwd string, approve ApprovalFunc) (*Agent, error) {
	absCwd, err := filepath.Abs(cwd)
	if err != nil {
		return nil, err
	}

	return &Agent{
		client:    client,
		cwd:       absCwd,
		approve:   approve,
		maxSteps:  defaultMaxSteps,
		readFiles: make(map[string]struct{}),
	}, nil
}

func (a *Agent) SetReporter(report EventFunc) {
	a.report = report
}

func (a *Agent) Run(ctx context.Context, model string, history []ollama.Message, userInput string) (RunResult, error) {
	if strings.TrimSpace(model) == "" {
		return RunResult{}, errors.New("model is required")
	}

	messages := make([]ollama.Message, 0, len(history)+3)
	messages = append(messages, ollama.Message{
		Role:    "system",
		Content: systemPrompt(a.cwd),
	})
	messages = append(messages, history...)
	messages = append(messages, ollama.Message{
		Role:    "user",
		Content: userInput,
	})
	malformedReplies := 0
	usedTool := false
	deniedActions := make(map[string]string)
	shellAttempts := 0

	for step := 0; step < a.maxSteps; step++ {
		resp, err := a.client.Chat(ctx, ollama.ChatRequest{
			Model:    model,
			Messages: messages,
			Options: map[string]any{
				"temperature": 0.0,
			},
		})
		if err != nil {
			return RunResult{}, err
		}

		choice, raw, err := parseDecision(resp.Message.Content)
		if err != nil {
			malformedReplies++
			if !usedTool && malformedReplies >= malformedRetryLimit {
				if answer := extractFallbackAnswer(resp.Message.Content); answer != "" {
					a.emit("tool", "parser", "Falling back to plain assistant response")
					return RunResult{Answer: answer}, nil
				}
			}
			a.emit("tool", "parser", "Model reply was malformed; requesting strict JSON retry")
			messages = append(messages,
				ollama.Message{
					Role:    "assistant",
					Content: resp.Message.Content,
				},
				ollama.Message{
					Role:    "user",
					Content: invalidDecisionRepairMessage(err),
				},
			)
			continue
		}
		malformedReplies = 0

		if summary := strings.TrimSpace(choice.Thought); summary != "" {
			a.emit("thought", "", summary)
		}

		messages = append(messages, ollama.Message{
			Role:    "assistant",
			Content: raw,
		})

		switch choice.Action {
		case "final":
			if strings.TrimSpace(choice.Final) == "" {
				return RunResult{}, errors.New("agent returned an empty final answer")
			}
			return RunResult{Answer: choice.Final}, nil
		case "tool":
			usedTool = true
			if choice.Tool == "shell" {
				shellAttempts++
			}
			actionKey, actionSummary, keyErr := describeToolAction(choice.Tool, choice.Args)
			if keyErr == nil {
				if deniedSummary, denied := deniedActions[actionKey]; denied {
					a.emit("tool", "parser", "Stopping after repeated denied action")
					return RunResult{Answer: blockedByDeniedToolsMessage(map[string]string{actionKey: deniedSummary})}, nil
				}
			}
			toolResult, err := a.executeTool(ctx, choice.Tool, choice.Args)
			if err != nil {
				var deniedErr *approvalDeniedError
				if errors.As(err, &deniedErr) {
					if actionKey == "" {
						actionKey, actionSummary = deniedErr.Tool, deniedErr.Summary
					}
					if actionSummary == "" {
						actionSummary = deniedErr.Summary
					}
					deniedActions[actionKey] = actionSummary
					messages = append(messages, ollama.Message{
						Role:    "user",
						Content: deniedToolMessage(deniedErr.Tool, deniedErr.Summary),
					})
					continue
				}
				toolResult = "tool error: " + err.Error()
			}
			messages = append(messages, ollama.Message{
				Role:    "user",
				Content: toolResultMessage(choice.Tool, toolResult, shellAttempts),
			})
		default:
			return RunResult{}, fmt.Errorf("unknown action %q", choice.Action)
		}
	}

	if len(deniedActions) > 0 {
		return RunResult{Answer: blockedByDeniedToolsMessage(deniedActions)}, nil
	}

	return RunResult{}, fmt.Errorf("agent exceeded %d steps without a final answer", a.maxSteps)
}

func invalidDecisionRepairMessage(err error) string {
	return fmt.Sprintf("Your previous reply could not be parsed as the required JSON object (%v).\nReply again with exactly one JSON object and no markdown fences, prose, or explanation.\nValid examples:\n{\"thought\":\"inspect the workspace\",\"action\":\"tool\",\"tool\":\"list_files\",\"args\":{\"path\":\".\"}}\n{\"thought\":\"create the new file\",\"action\":\"tool\",\"tool\":\"write_file\",\"args\":{\"path\":\"test/main.go\",\"content\":\"package main\\n\\nimport \\\"fmt\\\"\\n\\nfunc main() {\\n\\tfmt.Println(\\\"hello world\\\")\\n}\\n\"}}\n{\"thought\":\"task is complete\",\"action\":\"final\",\"final\":\"Done.\"}", err)
}

func toolResultMessage(tool, result string, shellAttempts int) string {
	message := fmt.Sprintf("Tool result for %s:\n%s\n\nNow reply with exactly one JSON object and no markdown fences.\nIf you need another action, use {\"thought\":\"...\",\"action\":\"tool\",\"tool\":\"...\",\"args\":{...}}.\nIf the task is complete, use {\"thought\":\"...\",\"action\":\"final\",\"final\":\"...\"}.", tool, result)
	if tool == "shell" && shellAttempts >= 2 {
		message += "\nYou have already used shell multiple times in this task. Unless the last result clearly points to one specific next command, answer with a final summary of what you found."
	}
	return message
}

func deniedToolMessage(tool, summary string) string {
	return fmt.Sprintf("The %s action was denied by the user: %s.\nDo not request that same action again. Either answer with the information you already have or choose a different allowed action. Reply with exactly one JSON object.", tool, summary)
}

func blockedByDeniedToolsMessage(deniedActions map[string]string) string {
	summaries := make([]string, 0, len(deniedActions))
	for _, summary := range deniedActions {
		if strings.TrimSpace(summary) != "" {
			summaries = append(summaries, summary)
		}
	}
	if len(summaries) == 0 {
		return "I couldn't complete that because a required tool action was denied."
	}
	return "I couldn't complete that because required tool actions were denied: " + strings.Join(summaries, "; ")
}

func describeToolAction(tool string, args json.RawMessage) (string, string, error) {
	switch tool {
	case "list_files":
		var input listFilesArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", "", err
		}
		path := strings.TrimSpace(input.Path)
		if path == "" {
			path = "."
		}
		return tool + ":" + path, "list " + path, nil
	case "read_file":
		var input readFileArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", "", err
		}
		return tool + ":" + input.Path, "read " + input.Path, nil
	case "write_file":
		var input writeFileArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", "", err
		}
		return tool + ":" + input.Path, "write " + input.Path, nil
	case "shell":
		var input shellArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", "", err
		}
		command := strings.TrimSpace(input.Command)
		return tool + ":" + command, command, nil
	default:
		return tool, tool, nil
	}
}

func extractFallbackAnswer(content string) string {
	trimmed := strings.TrimSpace(content)
	if trimmed == "" {
		return ""
	}

	if fenced := extractFencedBlock(trimmed); fenced != "" {
		trimmed = strings.TrimSpace(fenced)
	}
	trimmed = strings.TrimSpace(stripFenceMarkers(trimmed))
	if trimmed == "" {
		return ""
	}

	if extracted := extractFirstJSONObject(trimmed); extracted != "" && strings.TrimSpace(extracted) == trimmed {
		return ""
	}

	return trimmed
}

func systemPrompt(cwd string) string {
	return fmt.Sprintf(`You are Roze, a local coding agent running against an Ollama model.

You are working inside this workspace:
%s

Your job is to help with software engineering tasks. You must always reply with exactly one JSON object and no extra text.

JSON schema:
{
  "thought": "brief reasoning for the next step",
  "action": "tool" | "final",
  "tool": "list_files" | "read_file" | "write_file" | "shell",
  "args": { ... },
  "final": "final answer for the user"
}

Rules:
- Use "tool" when you need more information or need to make a change.
- Use "final" only when the task is complete or you can directly answer.
- Keep "thought" concise.
- Use relative paths in args.
- Stay inside the provided workspace.
- Always inspect existing files with read_file before trying to update them.
- Prefer list_files and read_file before making edits.
- Use write_file to create or fully replace a file.
- Use shell only when a command is the right tool, never for sudo or privileged filesystem setup.
- Avoid repeated shell probing. After one or two shell checks, answer with the best conclusion from the results unless the last result clearly justifies one specific next command.
- Do not ask for confirmation yourself; the UI handles approvals.
- After receiving a tool result, continue from that new information.

Tool args:
- list_files: {"path":"."}
- read_file: {"path":"relative/path.txt"}
- write_file: {"path":"relative/path.txt","content":"full file contents"}
- shell: {"command":"go test ./..."}

Examples:
- {"thought":"inspect the current directory","action":"tool","tool":"list_files","args":{"path":"."}}
- {"thought":"read the current file before editing","action":"tool","tool":"read_file","args":{"path":"index.html"}}
- {"thought":"write the new program","action":"tool","tool":"write_file","args":{"path":"test/main.go","content":"package main\n\nimport \"fmt\"\n\nfunc main() {\n\tfmt.Println(\"hello world\")\n}\n"}}
- {"thought":"the change is complete","action":"final","final":"Created test/main.go with a Go hello world program."}
`, cwd)
}

func parseDecision(content string) (decision, string, error) {
	trimmed := normalizeDecisionContent(content)
	if extracted := extractFirstJSONObject(trimmed); extracted != "" {
		trimmed = extracted
	}

	var d decision
	if err := json.Unmarshal([]byte(trimmed), &d); err != nil {
		unfenced := stripFenceMarkers(trimmed)
		if unfenced != trimmed {
			trimmed = strings.TrimSpace(unfenced)
			if extracted := extractFirstJSONObject(trimmed); extracted != "" {
				trimmed = extracted
			}
			err = json.Unmarshal([]byte(trimmed), &d)
		}
		if err == nil {
			return normalizeDecision(d), trimmed, nil
		}

		sanitized := sanitizeJSONStringControls(trimmed)
		if sanitized == trimmed {
			return decision{}, "", err
		}
		if retryErr := json.Unmarshal([]byte(sanitized), &d); retryErr != nil {
			return decision{}, "", err
		}
		trimmed = sanitized
	}

	return normalizeDecision(d), trimmed, nil
}

func normalizeDecisionContent(content string) string {
	trimmed := strings.TrimSpace(content)
	if fenced := extractFencedBlock(trimmed); fenced != "" {
		trimmed = fenced
	}
	trimmed = strings.TrimSpace(trimmed)
	trimmed = strings.TrimPrefix(trimmed, "```json")
	trimmed = strings.TrimPrefix(trimmed, "```JSON")
	trimmed = strings.TrimPrefix(trimmed, "```")
	trimmed = strings.TrimSuffix(trimmed, "```")
	return strings.TrimSpace(trimmed)
}

func extractFencedBlock(content string) string {
	start := strings.Index(content, "```")
	if start == -1 {
		return ""
	}

	rest := content[start+3:]
	if newline := strings.IndexByte(rest, '\n'); newline != -1 {
		rest = rest[newline+1:]
	}

	end := strings.Index(rest, "```")
	if end == -1 {
		return ""
	}

	return rest[:end]
}

func stripFenceMarkers(content string) string {
	lines := strings.Split(content, "\n")
	filtered := make([]string, 0, len(lines))
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "```") && strings.Count(trimmed, "```") == 1 {
			continue
		}
		filtered = append(filtered, line)
	}

	joined := strings.Join(filtered, "\n")
	joined = strings.ReplaceAll(joined, "```json", "")
	joined = strings.ReplaceAll(joined, "```JSON", "")
	joined = strings.ReplaceAll(joined, "```", "")
	return joined
}

func normalizeDecision(d decision) decision {
	d.Action = strings.TrimSpace(d.Action)
	d.Tool = strings.TrimSpace(d.Tool)
	if d.Action == "" && d.Tool != "" {
		d.Action = "tool"
	}
	if _, ok := supportedTools[d.Action]; ok {
		if d.Tool == "" {
			d.Tool = d.Action
		}
		d.Action = "tool"
	}
	return d
}

func (a *Agent) emit(kind, tool, summary string) {
	if a.report == nil {
		return
	}
	a.report(Event{
		Kind:    kind,
		Tool:    tool,
		Summary: summary,
	})
}

func extractFirstJSONObject(content string) string {
	start := strings.IndexByte(content, '{')
	if start == -1 {
		return ""
	}

	depth := 0
	inString := false
	escaped := false

	for i := start; i < len(content); i++ {
		ch := content[i]
		if inString {
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == '"' {
				inString = false
			}
			continue
		}

		switch ch {
		case '"':
			inString = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return content[start : i+1]
			}
		}
	}

	return ""
}

func sanitizeJSONStringControls(content string) string {
	var b strings.Builder
	b.Grow(len(content))

	inString := false
	escaped := false

	for i := 0; i < len(content); i++ {
		ch := content[i]
		if inString {
			if escaped {
				b.WriteByte(ch)
				escaped = false
				continue
			}
			switch ch {
			case '\\':
				b.WriteByte(ch)
				escaped = true
			case '"':
				b.WriteByte(ch)
				inString = false
			case '\n':
				b.WriteString(`\n`)
			case '\r':
				b.WriteString(`\r`)
			case '\t':
				b.WriteString(`\t`)
			default:
				if ch < 0x20 {
					b.WriteString(fmt.Sprintf("\\u%04X", ch))
				} else {
					b.WriteByte(ch)
				}
			}
			continue
		}

		if ch == '"' {
			inString = true
		}
		b.WriteByte(ch)
	}

	return b.String()
}

func relativePath(base, target string) string {
	rel, err := filepath.Rel(base, target)
	if err != nil {
		return target
	}
	if rel == "." {
		return "."
	}
	return rel
}

func trimOutput(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	return text[:limit] + "\n...[truncated]"
}

func fileModeForPath(path string) os.FileMode {
	if strings.HasSuffix(path, ".sh") {
		return 0o755
	}
	return 0o644
}
