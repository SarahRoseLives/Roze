package ui

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"roze/internal/agent"
	"roze/internal/ollama"
)

const agentRunTimeout = 15 * time.Minute

type modelsLoadedMsg struct {
	models []string
	err    error
}

type agentDoneMsg struct {
	prompt string
	answer string
	err    error
}

type approvalRequestedMsg struct {
	request *agent.ApprovalRequest
}

type agentEventMsg struct {
	event agent.Event
}

type model struct {
	program    *tea.Program
	client     *ollama.Client
	host       string
	cwd        string
	history    []ollama.Message
	transcript []string
	models     []string
	modelIndex int
	input      textinput.Model
	viewport   viewport.Model
	spinner    spinner.Model
	width      int
	height     int
	busy       bool
	pending    *agent.ApprovalRequest
	status     string
	lastErr    error
	ready      bool
}

var (
	titleStyle = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("212"))
	metaStyle  = lipgloss.NewStyle().Foreground(lipgloss.Color("244"))
	userStyle  = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("81"))
	rozeStyle  = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("212"))
	errStyle   = lipgloss.NewStyle().Foreground(lipgloss.Color("203"))
	boxStyle   = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(lipgloss.Color("240")).Padding(0, 1)
)

func Run() error {
	host := strings.TrimSpace(os.Getenv("OLLAMA_HOST"))
	if host == "" {
		host = ollama.DefaultHost
	}

	cwd, err := os.Getwd()
	if err != nil {
		return err
	}

	m := newModel(host, cwd)
	p := tea.NewProgram(m, tea.WithAltScreen())
	m.program = p

	return p.Start()
}

func newModel(host, cwd string) *model {
	input := textinput.New()
	input.Placeholder = "Ask Roze to inspect, edit, or run something..."
	input.Focus()
	input.CharLimit = 0
	input.Prompt = "› "

	vp := viewport.New(0, 0)
	vp.SetContent("Loading Ollama models...")

	spin := spinner.New()
	spin.Spinner = spinner.Dot

	return &model{
		client:     ollama.NewClient(host),
		host:       host,
		cwd:        cwd,
		input:      input,
		viewport:   vp,
		spinner:    spin,
		transcript: []string{},
		status:     "Loading models from Ollama...",
	}
}

func (m *model) Init() tea.Cmd {
	return tea.Batch(m.spinner.Tick, m.loadModelsCmd())
}

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		m.ready = true
		m.viewport.Width = max(1, msg.Width-6)
		m.syncViewport()
		return m, nil
	case spinner.TickMsg:
		var cmd tea.Cmd
		m.spinner, cmd = m.spinner.Update(msg)
		return m, cmd
	case modelsLoadedMsg:
		if msg.err != nil {
			m.lastErr = msg.err
			m.status = "Could not reach Ollama. Start `ollama serve` and use /reload to retry."
			return m, nil
		}
		m.models = msg.models
		if len(m.models) == 0 {
			m.status = "No Ollama models found. Pull one with `ollama pull <model>` and use /reload."
			return m, nil
		}
		m.modelIndex = 0
		m.lastErr = nil
		m.status = fmt.Sprintf("Loaded %d model(s).", len(m.models))
		return m, nil
	case approvalRequestedMsg:
		m.pending = msg.request
		m.status = fmt.Sprintf("Approval required for %s.", msg.request.Tool)
		return m, nil
	case agentEventMsg:
		m.appendTranscript("tool", formatAgentEvent(msg.event))
		return m, nil
	case agentDoneMsg:
		m.busy = false
		m.pending = nil
		if msg.err != nil {
			m.lastErr = msg.err
			m.status = "Agent run failed."
			m.appendTranscript("error", "Error: "+msg.err.Error())
			return m, nil
		}
		m.lastErr = nil
		m.status = "Done."
		m.appendTranscript("roze", msg.answer)
		m.history = append(m.history,
			ollama.Message{Role: "user", Content: msg.prompt},
			ollama.Message{Role: "assistant", Content: msg.answer},
		)
		return m, nil
	case tea.KeyMsg:
		switch msg.String() {
		case "ctrl+c":
			return m, tea.Quit
		case "y":
			if m.pending != nil {
				return m, m.resolveApproval(true)
			}
		case "n":
			if m.pending != nil {
				return m, m.resolveApproval(false)
			}
		case "enter":
			prompt := strings.TrimSpace(m.input.Value())
			if m.busy || prompt == "" {
				return m, nil
			}
			if strings.HasPrefix(prompt, "/") {
				m.input.SetValue("")
				return m, m.handleSlashCommand(prompt)
			}
			if m.pending != nil {
				m.lastErr = fmt.Errorf("approval pending")
				m.status = "Resolve the pending approval with /approve or /deny."
				return m, nil
			}
			if strings.TrimSpace(m.selectedModel()) == "" {
				m.status = "No Ollama model selected."
				return m, nil
			}
			m.input.SetValue("")
			m.busy = true
			m.lastErr = nil
			m.status = "Roze is thinking..."
			m.appendTranscript("user", prompt)
			return m, m.runAgentCmd(prompt)
		}
	}

	var cmd tea.Cmd
	m.input, cmd = m.input.Update(msg)
	return m, cmd
}

func (m *model) View() string {
	if !m.ready {
		return "\n  Starting Roze..."
	}

	header := titleStyle.Render("Roze") + "  " + metaStyle.Render("Ollama coding agent")
	meta := metaStyle.Render(fmt.Sprintf("model: %s  host: %s  cwd: %s", m.selectedModelOrPlaceholder(), m.host, m.cwd))

	status := m.status
	if m.busy && m.pending == nil {
		status = m.spinner.View() + " " + status
	}
	if m.lastErr != nil {
		status = errStyle.Render(status)
	}

	var sections []string
	if m.pending != nil {
		sections = append(sections, boxStyle.Width(max(20, m.width-2)).Render(
			fmt.Sprintf("Approve %s?\n%s\n\nUse y / n or /approve /deny.", m.pending.Tool, m.pending.Summary),
		))
	}
	sections = append(sections, boxStyle.Width(max(20, m.width-2)).Render(m.input.View()))
	footer := strings.Join(sections, "\n")

	help := metaStyle.Render("enter submit • y / n approve or deny • /model <name|index|next|prev> • /models • /reload • /quit")
	nonBody := strings.Join([]string{header, meta, status, footer, help}, "\n")
	bodyHeight := max(3, m.height-lipgloss.Height(nonBody))
	m.viewport.Height = max(1, bodyHeight-2)
	body := boxStyle.Width(max(20, m.width-2)).Height(m.viewport.Height).Render(m.viewport.View())

	return strings.Join([]string{
		header,
		meta,
		status,
		body,
		footer,
		help,
	}, "\n")
}

func (m *model) loadModelsCmd() tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		models, err := m.client.ListModels(ctx)
		return modelsLoadedMsg{models: models, err: err}
	}
}

func (m *model) runAgentCmd(prompt string) tea.Cmd {
	previous := append([]ollama.Message(nil), m.history...)
	modelName := m.selectedModel()

	return func() tea.Msg {
		approve := func(ctx context.Context, req *agent.ApprovalRequest) (bool, error) {
			if m.program == nil {
				return false, fmt.Errorf("program not initialized")
			}

			decision := make(chan bool, 1)
			clone := *req
			clone.Decision = decision
			m.program.Send(approvalRequestedMsg{request: &clone})

			select {
			case ok := <-decision:
				return ok, nil
			case <-ctx.Done():
				return false, ctx.Err()
			}
		}

		ag, err := agent.New(m.client, m.cwd, approve)
		if err != nil {
			return agentDoneMsg{prompt: prompt, err: err}
		}
		ag.SetReporter(func(event agent.Event) {
			if m.program != nil {
				m.program.Send(agentEventMsg{event: event})
			}
		})

		ctx, cancel := context.WithTimeout(context.Background(), agentRunTimeout)
		defer cancel()

		result, err := ag.Run(ctx, modelName, previous, prompt)
		if err != nil {
			return agentDoneMsg{prompt: prompt, err: err}
		}

		return agentDoneMsg{prompt: prompt, answer: result.Answer}
	}
}

func (m *model) selectedModel() string {
	if len(m.models) == 0 || m.modelIndex < 0 || m.modelIndex >= len(m.models) {
		return ""
	}
	return m.models[m.modelIndex]
}

func (m *model) selectedModelOrPlaceholder() string {
	if model := m.selectedModel(); model != "" {
		return model
	}
	return "(none)"
}

func (m *model) appendTranscript(role, content string) {
	content = strings.TrimSpace(content)
	if content == "" {
		return
	}

	if role == "tool" {
		m.transcript = append(m.transcript, content)
		m.syncViewport()
		return
	}

	var prefix string
	switch role {
	case "user":
		prefix = userStyle.Render("you")
	case "roze":
		prefix = rozeStyle.Render("roze")
	case "error":
		prefix = errStyle.Render("error")
	default:
		prefix = metaStyle.Render("system")
	}

	block := fmt.Sprintf("%s\n%s", prefix, content)
	m.transcript = append(m.transcript, block)
	m.syncViewport()
}

func (m *model) syncViewport() {
	m.viewport.SetContent(strings.Join(m.transcript, "\n\n"))
	m.viewport.GotoBottom()
}

func (m *model) handleSlashCommand(input string) tea.Cmd {
	fields := strings.Fields(strings.TrimSpace(input))
	if len(fields) == 0 {
		return nil
	}

	switch fields[0] {
	case "/help":
		m.lastErr = nil
		m.status = "Commands: /models, /model <name|index|next|prev>, /reload, /approve, /deny, /quit."
		return nil
	case "/models":
		m.lastErr = nil
		if len(m.models) == 0 {
			m.status = "No Ollama models loaded."
			return nil
		}
		m.status = "Available models: " + strings.Join(m.models, ", ")
		return nil
	case "/reload":
		m.lastErr = nil
		m.status = "Reloading models..."
		return m.loadModelsCmd()
	case "/approve":
		if m.pending == nil {
			m.lastErr = fmt.Errorf("no approval pending")
			m.status = "There is no pending approval."
			return nil
		}
		return m.resolveApproval(true)
	case "/deny":
		if m.pending == nil {
			m.lastErr = fmt.Errorf("no approval pending")
			m.status = "There is no pending approval."
			return nil
		}
		return m.resolveApproval(false)
	case "/quit":
		return tea.Quit
	case "/model":
		if len(fields) < 2 {
			m.lastErr = fmt.Errorf("missing model selector")
			m.status = "Usage: /model <name|index|next|prev>"
			return nil
		}
		if err := m.switchModel(fields[1]); err != nil {
			m.lastErr = err
			m.status = err.Error()
			return nil
		}
		m.lastErr = nil
		m.status = "Current model: " + m.selectedModel()
		return nil
	default:
		m.lastErr = fmt.Errorf("unknown command")
		m.status = "Unknown command. Try /help."
		return nil
	}
}

func (m *model) switchModel(selector string) error {
	if len(m.models) == 0 {
		return fmt.Errorf("no models are loaded")
	}

	switch strings.ToLower(strings.TrimSpace(selector)) {
	case "next":
		m.modelIndex = (m.modelIndex + 1) % len(m.models)
		return nil
	case "prev", "previous":
		m.modelIndex--
		if m.modelIndex < 0 {
			m.modelIndex = len(m.models) - 1
		}
		return nil
	}

	if idx, err := strconv.Atoi(selector); err == nil {
		idx--
		if idx < 0 || idx >= len(m.models) {
			return fmt.Errorf("model index %d is out of range", idx+1)
		}
		m.modelIndex = idx
		return nil
	}

	needle := strings.ToLower(selector)
	for i, model := range m.models {
		if strings.EqualFold(model, selector) || strings.Contains(strings.ToLower(model), needle) {
			m.modelIndex = i
			return nil
		}
	}

	return fmt.Errorf("model %q not found", selector)
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func formatAgentEvent(event agent.Event) string {
	switch event.Kind {
	case "thought":
		return renderEventBlock("●", "Thinking", event.Summary)
	case "approval_requested":
		return renderEventBlock("●", fmt.Sprintf("Request approval (%s)", event.Tool), event.Summary)
	case "approval_approved":
		return renderEventBlock("✔", fmt.Sprintf("Approval granted (%s)", event.Tool), event.Summary)
	case "approval_denied":
		return renderEventBlock("✖", fmt.Sprintf("Approval denied (%s)", event.Tool), event.Summary)
	case "tool":
		if event.Tool == "" {
			return renderEventBlock("●", "Agent", event.Summary)
		}
		return renderEventBlock("●", formatToolEventTitle(event.Tool, event.Summary), event.Summary)
	default:
		return renderEventBlock("●", "Agent", event.Summary)
	}
}

func formatToolEventTitle(tool, summary string) string {
	lower := strings.ToLower(summary)
	switch {
	case strings.HasPrefix(lower, "running "):
		return fmt.Sprintf("Run %s", tool)
	case strings.HasPrefix(lower, "finished "):
		return fmt.Sprintf("Finished %s", tool)
	case strings.HasPrefix(lower, "reading "):
		return "Read file"
	case strings.HasPrefix(lower, "listing "):
		return "List files"
	case strings.HasPrefix(lower, "writing "):
		return "Write file"
	case strings.HasPrefix(lower, "wrote "):
		return "Wrote file"
	default:
		return strings.ReplaceAll(tool, "_", " ")
	}
}

func renderEventBlock(icon, title string, details ...string) string {
	lines := []string{fmt.Sprintf("%s %s", icon, title)}
	trimmed := make([]string, 0, len(details))
	for _, detail := range details {
		for _, line := range strings.Split(strings.TrimSpace(detail), "\n") {
			line = strings.TrimSpace(line)
			if line != "" {
				trimmed = append(trimmed, line)
			}
		}
	}
	for i, detail := range trimmed {
		prefix := "  │ "
		if i == len(trimmed)-1 {
			prefix = "  └ "
		}
		lines = append(lines, prefix+detail)
	}
	return strings.Join(lines, "\n")
}

func (m *model) resolveApproval(approved bool) tea.Cmd {
	if m.pending == nil {
		return nil
	}

	m.pending.Decision <- approved
	m.pending = nil
	m.lastErr = nil
	if approved {
		m.status = "Approved. Waiting for agent..."
	} else {
		m.status = "Denied. Waiting for agent..."
	}
	return nil
}
