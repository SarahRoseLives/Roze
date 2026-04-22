package ollama

import "testing"

func TestNewClientDoesNotSetHTTPTimeout(t *testing.T) {
	client := NewClient("")
	if client.httpClient.Timeout != 0 {
		t.Fatalf("expected chat client timeout to be disabled, got %v", client.httpClient.Timeout)
	}
}
