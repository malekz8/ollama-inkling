package api

import (
	"context"
	"net/http"
)

// InklingSetting is one setting of the Inkling fork as the server process
// sees it: GET or POST /api/inkling/settings.
type InklingSetting struct {
	Group   string `json:"group"`
	Name    string `json:"name"`    // environment variable
	Value   string `json:"value"`   // effective value at the next model load
	Default string `json:"default"` // value when the variable is unset
	Source  string `json:"source"`  // "env", "model", "plan" or "default"
	Help    string `json:"help"`
	Unused  string `json:"unused,omitempty"` // why the current configuration ignores it
	Error   string `json:"error,omitempty"`  // the value does not parse; the model will not load
}

// InklingSettingsRequest asks for the settings as they apply to Model
// (optional). GET /api/inkling/settings?model=name is the same request.
type InklingSettingsRequest struct {
	Model string `json:"model,omitempty"`
}

// InklingSettingsResponse is the reply of GET /api/inkling/settings.
type InklingSettingsResponse struct {
	Model    string           `json:"model,omitempty"`
	Settings []InklingSetting `json:"settings"`
	Note     string           `json:"note,omitempty"`
}

// InklingSettings reads the server's Inkling settings. model (optional) adds
// that model's Modelfile parameters (expert_mode). A stock Ollama server
// answers 404.
func (c *Client) InklingSettings(ctx context.Context, model string) (*InklingSettingsResponse, error) {
	var resp InklingSettingsResponse
	if err := c.do(ctx, http.MethodPost, "/api/inkling/settings", InklingSettingsRequest{Model: model}, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}
