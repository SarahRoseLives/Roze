package agent

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"roze/internal/ollama"
)

type fakeChatClient struct {
	responses []ollama.ChatResponse
	calls     int
}

func (f *fakeChatClient) Chat(_ context.Context, _ ollama.ChatRequest) (ollama.ChatResponse, error) {
	if f.calls >= len(f.responses) {
		return ollama.ChatResponse{}, errors.New("no more fake responses")
	}
	resp := f.responses[f.calls]
	f.calls++
	return resp, nil
}

func TestParseDecision(t *testing.T) {
	content := "```json\n{\"thought\":\"inspect\",\"action\":\"tool\",\"tool\":\"read_file\",\"args\":{\"path\":\"go.mod\"}}\n```"
	decision, raw, err := parseDecision(content)
	if err != nil {
		t.Fatalf("parseDecision returned error: %v", err)
	}
	if decision.Action != "tool" {
		t.Fatalf("expected tool action, got %q", decision.Action)
	}
	if decision.Tool != "read_file" {
		t.Fatalf("expected read_file tool, got %q", decision.Tool)
	}
	if raw == "" {
		t.Fatal("expected raw JSON payload")
	}
}

func TestParseDecisionNormalizesActionToolName(t *testing.T) {
	content := "{\"thought\":\"test\",\"action\":\"shell\",\"args\":{\"command\":\"go test ./...\"}}"
	decision, _, err := parseDecision(content)
	if err != nil {
		t.Fatalf("parseDecision returned error: %v", err)
	}
	if decision.Action != "tool" {
		t.Fatalf("expected normalized tool action, got %q", decision.Action)
	}
	if decision.Tool != "shell" {
		t.Fatalf("expected shell tool, got %q", decision.Tool)
	}
}

func TestParseDecisionExtractsWrappedJSON(t *testing.T) {
	content := "Here you go:\n```json\n{\"thought\":\"inspect\",\"action\":\"final\",\"final\":\"done\"}\n```\nThanks!"
	decision, _, err := parseDecision(content)
	if err != nil {
		t.Fatalf("parseDecision returned error: %v", err)
	}
	if decision.Action != "final" {
		t.Fatalf("expected final action, got %q", decision.Action)
	}
	if decision.Final != "done" {
		t.Fatalf("expected final payload, got %q", decision.Final)
	}
}

func TestParseDecisionHandlesLeadingFencedJSON(t *testing.T) {
	content := "```json\n{\"thought\":\"inspect\",\"action\":\"final\",\"final\":\"done\"}\n```\nextra trailing note"
	decision, _, err := parseDecision(content)
	if err != nil {
		t.Fatalf("parseDecision returned error: %v", err)
	}
	if decision.Action != "final" {
		t.Fatalf("expected final action, got %q", decision.Action)
	}
}

func TestParseDecisionHandlesInlineFencedJSON(t *testing.T) {
	content := "```json {\"thought\":\"inspect\",\"action\":\"final\",\"final\":\"done\"} ```"
	decision, _, err := parseDecision(content)
	if err != nil {
		t.Fatalf("parseDecision returned error: %v", err)
	}
	if decision.Action != "final" {
		t.Fatalf("expected final action, got %q", decision.Action)
	}
}

func TestParseDecisionSanitizesTabsInStrings(t *testing.T) {
	content := "{\n\"thought\":\"check\tport\",\"action\":\"shell\",\"args\":{\"command\":\"ss -ltnp | grep 8080\"}}\n"
	content += "}"
	decision, _, err := parseDecision(content)
	if err != nil {
		t.Fatalf("parseDecision returned error: %v", err)
	}
	if decision.Action != "tool" {
		t.Fatalf("expected normalized tool action, got %q", decision.Action)
	}
	if decision.Tool != "shell" {
		t.Fatalf("expected shell tool, got %q", decision.Tool)
	}
}

func TestResolvePathRejectsEscape(t *testing.T) {
	a := &Agent{cwd: "/tmp/work", readFiles: make(map[string]struct{})}
	if _, err := a.resolvePath("../secret.txt"); err == nil {
		t.Fatal("expected path escape to be rejected")
	}
}

func TestRunStopsOnDeniedApproval(t *testing.T) {
	client := &fakeChatClient{
		responses: []ollama.ChatResponse{
			{Message: ollama.Message{
				Role:    "assistant",
				Content: `{"thought":"check","action":"shell","args":{"command":"ls"}}`,
			}},
			{Message: ollama.Message{
				Role:    "assistant",
				Content: `{"thought":"wrap up","action":"final","final":"Shell access was denied, so I could not inspect the directory."}`,
			}},
		},
	}

	a, err := New(client, t.TempDir(), func(context.Context, *ApprovalRequest) (bool, error) {
		return false, nil
	})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	result, err := a.Run(context.Background(), "test-model", nil, "list files")
	if err != nil {
		t.Fatalf("expected graceful denial handling, got %v", err)
	}
	if result.Answer != "Shell access was denied, so I could not inspect the directory." {
		t.Fatalf("unexpected answer %q", result.Answer)
	}
	if client.calls != 2 {
		t.Fatalf("expected two model calls, got %d", client.calls)
	}
}

func TestRunDoesNotRepromptSameDeniedAction(t *testing.T) {
	approvalCalls := 0
	client := &fakeChatClient{
		responses: []ollama.ChatResponse{
			{Message: ollama.Message{
				Role:    "assistant",
				Content: `{"thought":"check service","action":"shell","args":{"command":"lsof -i :8080"}}`,
			}},
			{Message: ollama.Message{
				Role:    "assistant",
				Content: `{"thought":"try again","action":"shell","args":{"command":"lsof -i :8080"}}`,
			}},
		},
	}

	a, err := New(client, t.TempDir(), func(context.Context, *ApprovalRequest) (bool, error) {
		approvalCalls++
		return false, nil
	})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	result, err := a.Run(context.Background(), "test-model", nil, "what is on 8080")
	if err != nil {
		t.Fatalf("expected graceful denial handling, got %v", err)
	}
	if approvalCalls != 1 {
		t.Fatalf("expected one approval prompt, got %d", approvalCalls)
	}
	if !strings.Contains(result.Answer, "lsof -i :8080") {
		t.Fatalf("expected blocked answer to mention denied action, got %q", result.Answer)
	}
}

func TestRunRetriesAfterInvalidResponse(t *testing.T) {
	client := &fakeChatClient{
		responses: []ollama.ChatResponse{
			{Message: ollama.Message{
				Role:    "assistant",
				Content: "```oops",
			}},
			{Message: ollama.Message{
				Role:    "assistant",
				Content: `{"thought":"done","action":"final","final":"ok"}`,
			}},
		},
	}

	a, err := New(client, t.TempDir(), nil)
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	result, err := a.Run(context.Background(), "test-model", nil, "say hi")
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}
	if result.Answer != "ok" {
		t.Fatalf("expected final answer ok, got %q", result.Answer)
	}
	if client.calls != 2 {
		t.Fatalf("expected two model calls, got %d", client.calls)
	}
}

func TestRunFallsBackToPlainAnswerAfterRepeatedMalformedReplies(t *testing.T) {
	client := &fakeChatClient{
		responses: []ollama.ChatResponse{
			{Message: ollama.Message{Role: "assistant", Content: "I am doing well, thanks!"}},
			{Message: ollama.Message{Role: "assistant", Content: "I am doing well, thanks!"}},
			{Message: ollama.Message{Role: "assistant", Content: "I am doing well, thanks!"}},
		},
	}

	a, err := New(client, t.TempDir(), nil)
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	result, err := a.Run(context.Background(), "test-model", nil, "hi")
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}
	if result.Answer != "I am doing well, thanks!" {
		t.Fatalf("unexpected fallback answer %q", result.Answer)
	}
	if client.calls != malformedRetryLimit {
		t.Fatalf("expected %d model calls, got %d", malformedRetryLimit, client.calls)
	}
}

func TestToolResultMessageContainsStrictReminder(t *testing.T) {
	msg := toolResultMessage("list_files", "README.md", 0)
	if !strings.Contains(msg, "exactly one JSON object") {
		t.Fatalf("expected strict JSON reminder, got %q", msg)
	}
	if !strings.Contains(msg, "\"action\":\"tool\"") {
		t.Fatalf("expected tool example, got %q", msg)
	}
}

func TestToolResultMessageWarnsAfterRepeatedShellUse(t *testing.T) {
	msg := toolResultMessage("shell", "command exited with status 1 and produced no output", 2)
	if !strings.Contains(msg, "used shell multiple times") {
		t.Fatalf("expected repeated shell warning, got %q", msg)
	}
}

func TestRunShellReturnsInformativeNonZeroResult(t *testing.T) {
	a := &Agent{cwd: t.TempDir(), readFiles: make(map[string]struct{})}
	result, err := a.runShell(context.Background(), "false")
	if err != nil {
		t.Fatalf("runShell returned error: %v", err)
	}
	if !strings.Contains(result, "status 1") {
		t.Fatalf("expected exit status in result, got %q", result)
	}
}

func TestWriteExistingFileRequiresReadFirst(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "index.html")
	if err := os.WriteFile(path, []byte("<html>old</html>"), 0o644); err != nil {
		t.Fatalf("WriteFile returned error: %v", err)
	}

	a := &Agent{
		cwd:       dir,
		readFiles: make(map[string]struct{}),
	}

	if _, err := a.writeFile(context.Background(), "index.html", "<html>new</html>"); err == nil {
		t.Fatal("expected write to require prior read")
	}

	if _, err := a.readFile("index.html"); err != nil {
		t.Fatalf("readFile returned error: %v", err)
	}

	if _, err := a.writeFile(context.Background(), "index.html", "<html>new</html>"); err != nil {
		t.Fatalf("expected write after read to succeed, got %v", err)
	}
}

func TestExecuteToolReadThenWriteExistingFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "index.html")
	if err := os.WriteFile(path, []byte("<html>old</html>"), 0o644); err != nil {
		t.Fatalf("WriteFile returned error: %v", err)
	}

	a := &Agent{
		cwd:       dir,
		readFiles: make(map[string]struct{}),
	}

	readArgs, err := json.Marshal(map[string]string{"path": "index.html"})
	if err != nil {
		t.Fatalf("Marshal returned error: %v", err)
	}
	if _, err := a.executeTool(context.Background(), "read_file", readArgs); err != nil {
		t.Fatalf("executeTool read_file returned error: %v", err)
	}

	writeArgs, err := json.Marshal(map[string]string{"path": "index.html", "content": "<html>new</html>"})
	if err != nil {
		t.Fatalf("Marshal returned error: %v", err)
	}
	if _, err := a.executeTool(context.Background(), "write_file", writeArgs); err != nil {
		t.Fatalf("executeTool write_file returned error: %v", err)
	}
}
