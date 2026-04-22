package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

var errApprovalDenied = errors.New("tool denied by user")

type approvalDeniedError struct {
	Tool    string
	Summary string
}

func (e *approvalDeniedError) Error() string {
	return fmt.Sprintf("%s: %s", errApprovalDenied.Error(), e.Tool)
}

func (e *approvalDeniedError) Is(target error) bool {
	return target == errApprovalDenied
}

type listFilesArgs struct {
	Path string `json:"path"`
}

type readFileArgs struct {
	Path string `json:"path"`
}

type writeFileArgs struct {
	Path    string `json:"path"`
	Content string `json:"content"`
}

type shellArgs struct {
	Command string `json:"command"`
}

func (a *Agent) executeTool(ctx context.Context, tool string, args json.RawMessage) (string, error) {
	switch tool {
	case "list_files":
		var input listFilesArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", err
		}
		return a.listFiles(input.Path)
	case "read_file":
		var input readFileArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", err
		}
		return a.readFile(input.Path)
	case "write_file":
		var input writeFileArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", err
		}
		return a.writeFile(ctx, input.Path, input.Content)
	case "shell":
		var input shellArgs
		if err := json.Unmarshal(args, &input); err != nil {
			return "", err
		}
		return a.runShell(ctx, input.Command)
	default:
		return "", fmt.Errorf("unknown tool %q", tool)
	}
}

func (a *Agent) resolvePath(userPath string) (string, error) {
	if strings.TrimSpace(userPath) == "" {
		userPath = "."
	}

	cleaned := filepath.Clean(userPath)
	abs := cleaned
	if !filepath.IsAbs(abs) {
		abs = filepath.Join(a.cwd, abs)
	}

	abs, err := filepath.Abs(abs)
	if err != nil {
		return "", err
	}

	rel, err := filepath.Rel(a.cwd, abs)
	if err != nil {
		return "", err
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("path %q escapes the workspace", userPath)
	}

	return abs, nil
}

func (a *Agent) listFiles(path string) (string, error) {
	abs, err := a.resolvePath(path)
	if err != nil {
		return "", err
	}
	a.emit("tool", "list_files", "Listing "+relativePath(a.cwd, abs))

	entries, err := os.ReadDir(abs)
	if err != nil {
		return "", err
	}

	if len(entries) == 0 {
		return "(empty directory)", nil
	}

	lines := make([]string, 0, len(entries))
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() {
			name += "/"
		}
		lines = append(lines, name)
	}

	return strings.Join(lines, "\n"), nil
}

func (a *Agent) readFile(path string) (string, error) {
	abs, err := a.resolvePath(path)
	if err != nil {
		return "", err
	}
	a.emit("tool", "read_file", "Reading "+relativePath(a.cwd, abs))

	data, err := os.ReadFile(abs)
	if err != nil {
		return "", err
	}

	a.readFiles[abs] = struct{}{}

	return trimOutput(string(data), 128<<10), nil
}

func (a *Agent) writeFile(ctx context.Context, path, content string) (string, error) {
	abs, err := a.resolvePath(path)
	if err != nil {
		return "", err
	}

	if info, statErr := os.Stat(abs); statErr == nil && !info.IsDir() {
		if _, ok := a.readFiles[abs]; !ok {
			return "", fmt.Errorf("existing file %s must be read with read_file before write_file", relativePath(a.cwd, abs))
		}
	} else if statErr != nil && !errors.Is(statErr, os.ErrNotExist) {
		return "", statErr
	}

	if err := a.requestApproval(ctx, "write_file", fmt.Sprintf("Write %d bytes to %s", len(content), relativePath(a.cwd, abs))); err != nil {
		return "", err
	}
	a.emit("tool", "write_file", fmt.Sprintf("Writing %s", relativePath(a.cwd, abs)))

	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", err
	}

	if err := os.WriteFile(abs, []byte(content), fileModeForPath(abs)); err != nil {
		return "", err
	}

	a.emit("tool", "write_file", fmt.Sprintf("Wrote %s", relativePath(a.cwd, abs)))
	return "file written", nil
}

func (a *Agent) runShell(ctx context.Context, command string) (string, error) {
	command = strings.TrimSpace(command)
	if command == "" {
		return "", fmt.Errorf("shell command cannot be empty")
	}
	if strings.Contains(command, "sudo") {
		return "", fmt.Errorf("sudo is not allowed; use workspace file tools or an unprivileged command")
	}

	if err := a.requestApproval(ctx, "shell", command); err != nil {
		return "", err
	}
	a.emit("tool", "shell", "Running "+command)

	cmd := exec.CommandContext(ctx, "bash", "-lc", command)
	cmd.Dir = a.cwd
	output, err := cmd.CombinedOutput()
	if err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			status := fmt.Sprintf("command exited with status %d", exitErr.ExitCode())
			a.emit("tool", "shell", fmt.Sprintf("Finished %s (%s)", command, status))
			trimmed := strings.TrimSpace(string(output))
			if trimmed == "" {
				return status + " and produced no output", nil
			}
			return status + ":\n" + trimOutput(string(output), 64<<10), nil
		}
		return trimOutput(string(output), 64<<10), err
	}

	a.emit("tool", "shell", "Finished "+command)
	trimmed := strings.TrimSpace(string(output))
	if trimmed == "" {
		return "command completed successfully with no output", nil
	}
	return trimOutput(string(output), 64<<10), nil
}

func (a *Agent) requestApproval(ctx context.Context, tool, summary string) error {
	if a.approve == nil {
		return nil
	}
	a.emit("approval_requested", tool, summary)

	approved, err := a.approve(ctx, &ApprovalRequest{
		Tool:    tool,
		Summary: summary,
	})
	if err != nil {
		return err
	}
	if !approved {
		a.emit("approval_denied", tool, summary)
		return &approvalDeniedError{
			Tool:    tool,
			Summary: summary,
		}
	}
	a.emit("approval_approved", tool, summary)
	return nil
}
