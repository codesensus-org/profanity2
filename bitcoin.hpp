#ifndef HPP_BITCOIN
#define HPP_BITCOIN

/* The host's half of a Bitcoin search: reading the characters a pattern is
 * written in, and writing out the address a result's twenty bytes stand for.
 * The kernels' half is bitcoin.cl, and the two agree on what follows.
 *
 * A native SegWit address is "bc1q" and thirty-eight characters: thirty-two
 * that carry the twenty-byte HASH160 five bits at a time, then six of BIP-173
 * checksum. Patterns are written against those thirty-eight, so character 0 of
 * a mask is the one right after "bc1q". */

#include <cstdint>
#include <string>

#define PROFANITY_BECH32_CHARS 38
#define PROFANITY_BECH32_DATA_CHARS 32

static const char * const g_bech32Charset = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";

/* What a character is worth, 0 to 31, or -1 for one bech32 has no use for.
 * bech32 is one case or the other, never both, so either is read. */
inline int bech32Value(const char c) {
	const char lower = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;

	for (int i = 0; i < 32; ++i) {
		if (g_bech32Charset[i] == lower) {
			return i;
		}
	}

	return -1;
}

/* What a mask may use to say "any character here". Not X, which every hex
 * mask uses, because x is a bech32 character. Anything else that is not in the
 * alphabet is a mistake rather than a wildcard: b, i, o and 1 are left out of
 * bech32 precisely because they are easy to mistype, and a search for one would
 * run forever. */
inline bool bech32Wildcard(const char c) {
	return c == '?' || c == '.' || c == '_' || c == '*';
}

inline uint32_t bech32PolymodStep(uint32_t c, const uint32_t v) {
	static const uint32_t generator[5] = { 0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3 };
	const uint32_t b = c >> 25;

	c = ((c & 0x1ffffff) << 5) ^ v;
	for (int i = 0; i < 5; ++i) {
		if ((b >> i) & 1) {
			c ^= generator[i];
		}
	}

	return c;
}

/* The bc1q address of a twenty-byte witness program, BIP-173 from the top:
 * the human-readable part expanded and the witness version run through the
 * checksum, rather than the starting state bitcoin.cl folds them into, so that
 * the two being written differently is what a test of either can check. */
inline std::string bech32Address(const uint8_t * const hash) {
	uint8_t values[PROFANITY_BECH32_DATA_CHARS];
	uint32_t accumulator = 0;
	int bits = 0;
	int count = 0;

	for (int i = 0; i < 20; ++i) {
		accumulator = (accumulator << 8) | hash[i];
		bits += 8;

		while (bits >= 5) {
			bits -= 5;
			values[count++] = (accumulator >> bits) & 31;
		}
	}

	const std::string hrp = "bc";
	uint32_t c = 1;

	for (const char ch : hrp) {
		c = bech32PolymodStep(c, (uint32_t)ch >> 5);
	}
	c = bech32PolymodStep(c, 0);
	for (const char ch : hrp) {
		c = bech32PolymodStep(c, (uint32_t)ch & 31);
	}

	c = bech32PolymodStep(c, 0); // witness version
	for (int i = 0; i < PROFANITY_BECH32_DATA_CHARS; ++i) {
		c = bech32PolymodStep(c, values[i]);
	}
	for (int i = 0; i < 6; ++i) {
		c = bech32PolymodStep(c, 0);
	}
	c ^= 1;

	std::string address = hrp + "1" + g_bech32Charset[0];
	for (int i = 0; i < PROFANITY_BECH32_DATA_CHARS; ++i) {
		address += g_bech32Charset[values[i]];
	}
	for (int i = 0; i < 6; ++i) {
		address += g_bech32Charset[(c >> (5 * (5 - i))) & 31];
	}

	return address;
}

#endif /* HPP_BITCOIN */
