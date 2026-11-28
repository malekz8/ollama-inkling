package mlxrunner

import "testing"

func TestParseSpecLenient(t *testing.T) {
	for v, want := range map[string]float64{"": 0, "off": 0, "0": 0, "0.3": 0.3, "1": 1} {
		if got, err := parseSpecLenient(v); err != nil || got != want {
			t.Fatalf("%q: %v %v, want %v", v, got, err, want)
		}
	}
	for _, bad := range []string{"-0.1", "1.5", "x"} {
		if _, err := parseSpecLenient(bad); err == nil {
			t.Fatalf("%q accepted", bad)
		}
	}
}
