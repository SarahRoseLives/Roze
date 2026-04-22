package ui

import (
	"strings"
	"testing"

	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"roze/internal/agent"
)

func TestSwitchModelBySelector(t *testing.T) {
	m := &model{
		models:     []string{"qwen2.5-coder:7b", "llama3.2:3b", "deepseek-coder:6.7b"},
		modelIndex: 0,
	}

	if err := m.switchModel("2"); err != nil {
		t.Fatalf("switch by index failed: %v", err)
	}
	if got := m.selectedModel(); got != "llama3.2:3b" {
		t.Fatalf("expected second model, got %q", got)
	}

	if err := m.switchModel("deepseek"); err != nil {
		t.Fatalf("switch by partial name failed: %v", err)
	}
	if got := m.selectedModel(); got != "deepseek-coder:6.7b" {
		t.Fatalf("expected deepseek model, got %q", got)
	}

	if err := m.switchModel("prev"); err != nil {
		t.Fatalf("switch prev failed: %v", err)
	}
	if got := m.selectedModel(); got != "llama3.2:3b" {
		t.Fatalf("expected previous model, got %q", got)
	}
}

func TestHandleSlashCommand(t *testing.T) {
	m := &model{
		models:     []string{"qwen2.5-coder:7b", "llama3.2:3b"},
		modelIndex: 0,
	}

	if cmd := m.handleSlashCommand("/model next"); cmd != nil {
		t.Fatal("expected /model next to complete without async command")
	}
	if got := m.selectedModel(); got != "llama3.2:3b" {
		t.Fatalf("expected model to advance, got %q", got)
	}
	if m.status != "Current model: llama3.2:3b" {
		t.Fatalf("unexpected status %q", m.status)
	}
}

func TestHandleApprovalCommands(t *testing.T) {
	decision := make(chan bool, 1)
	m := &model{
		pending: &agent.ApprovalRequest{
			Tool:     "shell",
			Summary:  "ls",
			Decision: decision,
		},
	}

	if cmd := m.handleSlashCommand("/approve"); cmd != nil {
		t.Fatal("expected /approve to resolve synchronously")
	}
	select {
	case approved := <-decision:
		if !approved {
			t.Fatal("expected approval decision to be true")
		}
	default:
		t.Fatal("expected approval decision to be sent")
	}
	if m.pending != nil {
		t.Fatal("expected pending approval to clear")
	}
}

func TestHandleDenyCommand(t *testing.T) {
	decision := make(chan bool, 1)
	m := &model{
		pending: &agent.ApprovalRequest{
			Tool:     "shell",
			Summary:  "ls",
			Decision: decision,
		},
	}

	if cmd := m.handleSlashCommand("/deny"); cmd != nil {
		t.Fatal("expected /deny to resolve synchronously")
	}
	select {
	case approved := <-decision:
		if approved {
			t.Fatal("expected denial decision to be false")
		}
	default:
		t.Fatal("expected denial decision to be sent")
	}
}

func TestFormatAgentEvent(t *testing.T) {
	got := formatAgentEvent(agent.Event{
		Kind:    "approval_requested",
		Tool:    "write_file",
		Summary: "Write 100 bytes to index.html",
	})
	want := "● Request approval (write_file)\n  └ Write 100 bytes to index.html"
	if got != want {
		t.Fatalf("expected %q, got %q", want, got)
	}
}

func TestFormatAgentThoughtEvent(t *testing.T) {
	got := formatAgentEvent(agent.Event{
		Kind:    "thought",
		Summary: "Read the current file before editing it",
	})
	want := "● Thinking\n  └ Read the current file before editing it"
	if got != want {
		t.Fatalf("expected %q, got %q", want, got)
	}
}

func TestFormatToolEvent(t *testing.T) {
	got := formatAgentEvent(agent.Event{
		Kind:    "tool",
		Tool:    "shell",
		Summary: "Running mkdir test",
	})
	want := "● Run shell\n  └ Running mkdir test"
	if got != want {
		t.Fatalf("expected %q, got %q", want, got)
	}
}

func TestApprovalKeysWhilePending(t *testing.T) {
	decision := make(chan bool, 1)
	m := &model{
		pending: &agent.ApprovalRequest{
			Tool:     "write_file",
			Summary:  "Write index.html",
			Decision: decision,
		},
	}

	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'y'}})
	typed := updated.(*model)
	select {
	case approved := <-decision:
		if !approved {
			t.Fatal("expected y to approve")
		}
	default:
		t.Fatal("expected approval decision to be sent")
	}
	if typed.pending != nil {
		t.Fatal("expected pending approval to clear")
	}
}

func TestViewFitsWindowHeight(t *testing.T) {
	m := &model{
		ready:      true,
		width:      100,
		height:     24,
		status:     "Ready.",
		transcript: []string{strings.Repeat("line\n", 40)},
	}
	m.viewport = viewport.New(0, 0)
	m.input = textinput.New()
	m.input.SetValue("hello")
	rendered := m.View()
	if got := lipgloss.Height(rendered); got > m.height {
		t.Fatalf("expected rendered view to fit height %d, got %d", m.height, got)
	}
}
