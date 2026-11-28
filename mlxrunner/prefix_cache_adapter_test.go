package mlxrunner

import "testing"

// An adapter's KV state must never serve a plain request or the reverse:
// their keys carry different salts.
func TestAdapterSaltSeparatesCacheState(t *testing.T) {
	forEachEnv(t, func(t *testing.T, env *testEnv) {
		pc := env.pc
		const salt = 0x8000_1234
		prompt := []int32{1, 2, 3, 4, 5, 6, 7, 8}
		simulateRequest(t, pc, prompt, []int32{20, 21})

		adapted := simulateSaltedRequest(t, pc, prompt, []int32{30, 31}, salt)
		if len(adapted.remaining) != len(prompt) {
			t.Fatalf("adapter request reused plain state: remaining %d, want %d", len(adapted.remaining), len(prompt))
		}
		// The adapter's own follow-up turn hits its own state.
		again := simulateSaltedRequest(t, pc, append(append([]int32{}, prompt...), 30, 31, 9), nil, salt)
		if len(again.remaining) >= len(prompt) {
			t.Fatalf("adapter follow-up missed its own cache: remaining %d", len(again.remaining))
		}
		// A plain follow-up may reuse the plain prompt state, never the
		// adapter's generated tokens 30, 31.
		plain := simulateRequest(t, pc, append(append([]int32{}, prompt...), 30, 31, 9), nil)
		if len(plain.remaining) < 3 {
			t.Fatalf("plain request reused adapter state: remaining %d, want >= 3", len(plain.remaining))
		}
		checkTrieInvariants(t, pc.root)
	})
}

func TestSaltedKeyTokens(t *testing.T) {
	tokens := []int32{0, 5, 200057}
	plain := effectiveKeyTokens(tokens, nil)
	salted := saltedKeyTokens(tokens, nil, 1<<31|7)
	for i := range tokens {
		if plain[i] != uint32(tokens[i]) || salted[i] == plain[i] || salted[i]&(1<<31) == 0 {
			t.Fatalf("token %d: plain %#x salted %#x", tokens[i], plain[i], salted[i])
		}
	}
	s := &cacheSession{effInputs: salted, outputs: []int32{9}, salt: 1<<31 | 7, cache: &prefixCache{}}
	keys := s.storedKeys()
	if uint32(keys[len(keys)-1]) != 9^(1<<31|7) {
		t.Fatalf("generated token key %#x is not salted", keys[len(keys)-1])
	}
}
