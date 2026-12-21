/* test_bitcoin.cpp
 * ================
 * Correctness tests for the Bitcoin search, run through the tests/harness.cl
 * wrappers over the real functions in bitcoin.cl:
 *
 * 1. bitcoin_hash160 reproduces HASH160 of compressed public keys computed with
 *    an independent SHA-256 and RIPEMD-160 (Python's hashlib), BIP-173's own
 *    example among them.
 * 2. The thirty-eight characters the scorers read are the ones bech32Address in
 *    bitcoin.hpp writes after "bc1q", checksum included. That one works the
 *    checksum out from the human-readable part up, so it does not share the
 *    folded starting state the kernel uses.
 * 3. --bech32 scores agree with a host-side reference that works on the address
 *    as text, for anchored and floating masks, and a mask cut out of an address
 *    scores a full match on it wherever it was cut from — the checksum too.
 * 4. --bech32-count agrees with counting the characters in the text.
 * 5. Mode::bech32 decides correctly when the checksum is needed, and refuses
 *    characters bech32 does not have.
 *
 * Build & run (see tests/Makefile), from the repository root:
 *   cd tests && make test_bitcoin.x64 && cd .. && ./tests/test_bitcoin.x64 [num_random_cases]
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "testutil.hpp"

#include "../bitcoin.hpp"
#include "../Mode.hpp"

static std::mt19937_64 g_rng(0xB17C0);
static int g_failures = 0;

typedef std::vector<uint8_t> Hash;

static void check(const bool ok, const std::string & what) {
	if (!ok) {
		++g_failures;
		std::printf("  FAIL: %s\n", what.c_str());
	}
}

static Hash fromHex(const std::string & hex) {
	Hash out(hex.size() / 2);
	for (size_t i = 0; i < out.size(); ++i) {
		out[i] = (uint8_t)std::stoul(hex.substr(i * 2, 2), NULL, 16);
	}
	return out;
}

static std::string toHex(const Hash & bytes) {
	static const char digits[] = "0123456789abcdef";
	std::string out;
	for (const uint8_t byte : bytes) {
		out += digits[byte >> 4];
		out += digits[byte & 0xF];
	}
	return out;
}

static Hash randomHash() {
	Hash hash(20);
	for (uint8_t & byte : hash) {
		byte = (uint8_t)g_rng();
	}
	return hash;
}

// The thirty-eight characters a pattern is written against.
static std::string body(const Hash & hash) {
	return bech32Address(hash.data()).substr(4);
}

/* ------------------------------------------------------------------------ */
/* Kernel runners                                                            */
/* ------------------------------------------------------------------------ */

static cl_mem buffer(const ClSetup & s, const cl_mem_flags flags, const size_t size, const void * const data) {
	cl_int err;
	cl_mem mem = clCreateBuffer(s.context, flags | (data ? CL_MEM_COPY_HOST_PTR : 0), size, (void *)data, &err);
	clCheck(err, "clCreateBuffer");
	return mem;
}

static void run(const ClSetup & s, const char * const name, const std::vector<cl_mem> & args, const size_t count) {
	cl_int err;
	cl_kernel kernel = clCreateKernel(s.program, name, &err);
	clCheck(err, name);
	for (size_t i = 0; i < args.size(); ++i) {
		clCheck(clSetKernelArg(kernel, (cl_uint)i, sizeof(cl_mem), &args[i]), "clSetKernelArg");
	}
	clCheck(clEnqueueNDRangeKernel(s.queue, kernel, 1, NULL, &count, NULL, 0, NULL, NULL), "clEnqueueNDRangeKernel");
	clCheck(clFinish(s.queue), "clFinish");
	clReleaseKernel(kernel);
}

static std::vector<uint8_t> flatten(const std::vector<Hash> & hashes) {
	std::vector<uint8_t> flat;
	for (const Hash & hash : hashes) {
		flat.insert(flat.end(), hash.begin(), hash.end());
	}
	return flat;
}

static std::vector<int> score(const ClSetup & s, const char * const kernel, const Mode & mode, const std::vector<Hash> & hashes) {
	const std::vector<uint8_t> flat = flatten(hashes);
	std::vector<int> scores(hashes.size(), -1);

	cl_mem hashBuf = buffer(s, CL_MEM_READ_ONLY, flat.size(), flat.data());
	cl_mem data1Buf = buffer(s, CL_MEM_READ_ONLY, sizeof(mode.data1), mode.data1);
	cl_mem data2Buf = buffer(s, CL_MEM_READ_ONLY, sizeof(mode.data2), mode.data2);
	cl_mem scoreBuf = buffer(s, CL_MEM_WRITE_ONLY, scores.size() * sizeof(int), NULL);

	run(s, kernel, { hashBuf, data1Buf, data2Buf, scoreBuf }, hashes.size());
	clCheck(clEnqueueReadBuffer(s.queue, scoreBuf, CL_TRUE, 0, scores.size() * sizeof(int), scores.data(), 0, NULL, NULL), "read scores");

	clReleaseMemObject(hashBuf);
	clReleaseMemObject(data1Buf);
	clReleaseMemObject(data2Buf);
	clReleaseMemObject(scoreBuf);
	return scores;
}

/* ------------------------------------------------------------------------ */
/* 1. HASH160                                                                */
/* ------------------------------------------------------------------------ */

struct Hash160Vector {
	const char * x;
	unsigned parity;
	const char * hash160;
};

// From Python's hashlib: RIPEMD160(SHA256(0x02 | parity, x)). The first is the
// generator, whose address is BIP-173's bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4;
// then 2G, 3G and 0xdeadbeef·G, random words that are not points at all — the
// hash does not care — and the two extremes of a 256-bit x.
static const Hash160Vector g_hash160[] = {
	{ "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", 0, "751e76e8199196d454941c45d1b3a323f1433bd6" },
	{ "c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5", 0, "06afd46bcdfd22ef94ac122aa11f241244a37ecc" },
	{ "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9", 0, "7dd65592d0ab2fe0d0257d571abf032cd9db93dc" },
	{ "76d2fdf1302d1fa9556f4df94ec84cefba6d482e54f47c6c2a238c1baa560f0e", 0, "3cb82382e846d6bbdbbf118f6e2119d84b0662fe" },
	{ "d23f0824128b2f330c5c7fd0a6a3a4506513270e269e0d37f2a74de452e6b438", 1, "0d1f1a67bc7d3022851030cccddc1d6e59df93f6" },
	{ "099950d836f675cc81e74ef5e8e25d940ed904759531985d5d9dc9f81818e811", 0, "bf1906b0e773a4dad418fe63112cdba7032f0ea9" },
	{ "0f21ddb66cad4a268d116ece1738f7d93d9c172411e20b8f6b0d549b6f03675a", 1, "84bee6784346e74690b8e2568884d66ffd1af04d" },
	{ "f29d0da9953f48f1a09f76b5a170b33839263059f28c105d1fb17c2390c192cf", 0, "370a6c836e42ccf95b08ac838915524b7fb64f2b" },
	{ "8e81973e0becd7b03898d190f9ebdacc0cb1e29c658cda1495e60af593bd04cf", 1, "bab9400be5d1e853644d7c0e8407932d80ecfa07" },
	{ "0000000000000000000000000000000000000000000000000000000000000000", 0, "3625c4a2ea974760a816368fd15de771594476e7" },
	{ "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", 1, "be584670ea13a11171ca218b60e0c66d0e54fcae" },
};

static void testHash160(const ClSetup & s) {
	std::printf("HASH160 of compressed points\n");

	const size_t count = sizeof(g_hash160) / sizeof(g_hash160[0]);
	std::vector<mp_number> xs(count);
	std::vector<cl_uint> parities(count);

	for (size_t i = 0; i < count; ++i) {
		const Hash bytes = fromHex(g_hash160[i].x);
		for (int w = 0; w < 8; ++w) {
			// mp_number is little-endian words; the hex is big endian.
			const int at = (7 - w) * 4;
			xs[i].d[w] = ((cl_uint)bytes[at] << 24) | ((cl_uint)bytes[at + 1] << 16) | ((cl_uint)bytes[at + 2] << 8) | bytes[at + 3];
		}
		parities[i] = g_hash160[i].parity;
	}

	cl_mem xBuf = buffer(s, CL_MEM_READ_ONLY, xs.size() * sizeof(mp_number), xs.data());
	cl_mem pBuf = buffer(s, CL_MEM_READ_ONLY, parities.size() * sizeof(cl_uint), parities.data());
	cl_mem hBuf = buffer(s, CL_MEM_WRITE_ONLY, count * 20, NULL);
	run(s, "k_hash160", { xBuf, pBuf, hBuf }, count);

	std::vector<uint8_t> out(count * 20);
	clCheck(clEnqueueReadBuffer(s.queue, hBuf, CL_TRUE, 0, out.size(), out.data(), 0, NULL, NULL), "read hashes");

	for (size_t i = 0; i < count; ++i) {
		const std::string got = toHex(Hash(out.begin() + i * 20, out.begin() + (i + 1) * 20));
		check(got == g_hash160[i].hash160, "HASH160 of x=" + std::string(g_hash160[i].x) + " parity " + std::to_string(g_hash160[i].parity) + ": got " + got + ", want " + g_hash160[i].hash160);
	}

	// And the address the first of them makes is BIP-173's example.
	const std::string address = bech32Address(fromHex(g_hash160[0].hash160).data());
	check(address == "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", "bech32Address of BIP-173's example: got " + address);

	clReleaseMemObject(xBuf);
	clReleaseMemObject(pBuf);
	clReleaseMemObject(hBuf);
}

/* ------------------------------------------------------------------------ */
/* 2. The characters                                                         */
/* ------------------------------------------------------------------------ */

static void testChars(const ClSetup & s, const size_t cases) {
	std::printf("bech32 characters and checksum, %zu hashes\n", cases);

	std::vector<Hash> hashes;
	hashes.push_back(Hash(20, 0x00));
	hashes.push_back(Hash(20, 0xFF));
	hashes.push_back(fromHex(g_hash160[0].hash160));
	while (hashes.size() < cases) {
		hashes.push_back(randomHash());
	}

	const std::vector<uint8_t> flat = flatten(hashes);
	cl_mem hashBuf = buffer(s, CL_MEM_READ_ONLY, flat.size(), flat.data());
	cl_mem charBuf = buffer(s, CL_MEM_WRITE_ONLY, hashes.size() * PROFANITY_BECH32_CHARS, NULL);
	run(s, "k_bech32_chars", { hashBuf, charBuf }, hashes.size());

	std::vector<uint8_t> chars(hashes.size() * PROFANITY_BECH32_CHARS);
	clCheck(clEnqueueReadBuffer(s.queue, charBuf, CL_TRUE, 0, chars.size(), chars.data(), 0, NULL, NULL), "read chars");

	int bad = 0;
	for (size_t i = 0; i < hashes.size(); ++i) {
		std::string got;
		for (int c = 0; c < PROFANITY_BECH32_CHARS; ++c) {
			got += g_bech32Charset[chars[i * PROFANITY_BECH32_CHARS + c] & 31];
		}
		const std::string want = body(hashes[i]);
		if (got != want && bad++ < 5) {
			check(false, "characters of " + toHex(hashes[i]) + ": got " + got + ", want " + want);
		}
	}
	if (bad > 5) {
		check(false, std::to_string(bad) + " hashes disagreed in all");
	}

	clReleaseMemObject(hashBuf);
	clReleaseMemObject(charBuf);
}

/* ------------------------------------------------------------------------ */
/* 3. --bech32                                                               */
/* ------------------------------------------------------------------------ */

static int refScore(const std::string & mask, const std::string & text) {
	const int length = (int)mask.size();
	int best = 0;

	for (int at = 0; at + length <= PROFANITY_BECH32_CHARS; ++at) {
		int run = 0;
		for (int i = 0; i < length; ++i) {
			if (bech32Wildcard(mask[i])) {
				continue;
			}
			if (bech32Value(mask[i]) != bech32Value(text[at + i])) {
				break;
			}
			++run;
		}
		best = std::max(best, run);
	}

	return best;
}

static int pinnedCount(const std::string & mask) {
	int count = 0;
	for (const char c : mask) {
		count += bech32Wildcard(c) ? 0 : 1;
	}
	return count;
}

static std::string anchored(const std::string & pattern, const bool atEnd) {
	const std::string pad(PROFANITY_BECH32_CHARS - pattern.size(), '?');
	return atEnd ? pad + pattern : pattern + pad;
}

static void testMask(const ClSetup & s, const std::string & mask, const std::vector<Hash> & hashes) {
	const Mode mode = Mode::bech32(mask);
	const std::vector<int> scores = score(s, "k_score_bech32", mode, hashes);

	int bad = 0;
	for (size_t i = 0; i < hashes.size(); ++i) {
		const int want = refScore(mask, body(hashes[i]));
		if (scores[i] != want && bad++ < 3) {
			check(false, "mask " + mask + " on " + body(hashes[i]) + ": got " + std::to_string(scores[i]) + ", want " + std::to_string(want));
		}
	}
	if (bad > 3) {
		check(false, "mask " + mask + ": " + std::to_string(bad) + " hashes disagreed in all");
	}
}

static void testBech32(const ClSetup & s, const size_t cases) {
	std::printf("--bech32 against the reference, %zu hashes a mask\n", cases);

	std::vector<Hash> hashes;
	while (hashes.size() < cases) {
		hashes.push_back(randomHash());
	}

	const char * const masks[] = {
		"q", "qq", "qqqq", "w508d6", "l?l", "?3j?", "xyz", "QQQ", "7lq*q", "ac",
	};
	for (const char * const pattern : masks) {
		testMask(s, pattern, hashes);
		testMask(s, anchored(pattern, false), hashes);
		testMask(s, anchored(pattern, true), hashes);
	}

	// A mask cut out of each address, from every place it could be cut from,
	// must score as a full match on that address — the cuts that reach into
	// the checksum included, which a mismatch in its computation would fail.
	std::printf("--bech32 on masks cut from the address they are scored on\n");
	int bad = 0;
	for (size_t i = 0; i < 24 && i < hashes.size(); ++i) {
		const std::string text = body(hashes[i]);
		for (const int length : { 1, 4, 7 }) {
			for (int at = 0; at + length <= PROFANITY_BECH32_CHARS; ++at) {
				const std::string cut = text.substr(at, length);
				for (const std::string &mask : std::vector<std::string>{ cut, anchored(std::string(at, '?') + cut, false) }) {
					const std::vector<int> got = score(s, "k_score_bech32", Mode::bech32(mask), { hashes[i] });
					if (got[0] != pinnedCount(mask) && bad++ < 5) {
						check(false, "mask " + mask + " cut from " + text + ": got " + std::to_string(got[0]) + ", want " + std::to_string(pinnedCount(mask)));
					}
				}
			}
		}
	}
	if (bad > 5) {
		check(false, std::to_string(bad) + " cut masks failed in all");
	}
}

/* ------------------------------------------------------------------------ */
/* 4. --bech32-count                                                         */
/* ------------------------------------------------------------------------ */

static void testCount(const ClSetup & s, const size_t cases) {
	std::printf("--bech32-count against counting the text, %zu hashes\n", cases);

	std::vector<Hash> hashes;
	hashes.push_back(Hash(20, 0x00)); // all q in the data
	while (hashes.size() < cases) {
		hashes.push_back(randomHash());
	}

	for (const char c : std::string("qpl7x0")) {
		const std::vector<int> scores = score(s, "k_score_bech32count", Mode::bech32Count(c), hashes);
		int bad = 0;
		for (size_t i = 0; i < hashes.size(); ++i) {
			const std::string text = body(hashes[i]);
			const int want = (int)std::count(text.begin(), text.end(), c);
			if (scores[i] != want && bad++ < 3) {
				check(false, std::string("count of ") + c + " in " + text + ": got " + std::to_string(scores[i]) + ", want " + std::to_string(want));
			}
		}
	}
}

/* ------------------------------------------------------------------------ */
/* 5. Mode::bech32                                                           */
/* ------------------------------------------------------------------------ */

static void testMode() {
	std::printf("Mode::bech32 encoding\n");

	check(!Mode::bech32(anchored("qqq", false)).bech32Checksum, "an anchored prefix needs no checksum");
	check(!Mode::bech32(anchored(std::string(32, 'q'), false)).bech32Checksum, "an anchored mask ending on the last data character needs no checksum");
	check(Mode::bech32(anchored("q", true)).bech32Checksum, "an anchored suffix needs the checksum");
	check(Mode::bech32("qqq").bech32Checksum, "a floating mask needs the checksum");
	check(Mode::bech32Count('q').bech32Checksum, "counting needs the checksum");

	const Mode upper = Mode::bech32("QP?Z");
	check(upper.data1[PROFANITY_MODE_DATA - 1] == 3 && upper.data2[PROFANITY_MODE_DATA - 1] == 4, "QP?Z pins three characters of four");
	check(upper.data2[0] == 0 && upper.data2[1] == 1 && upper.data2[2] == 2 && upper.data1[2] == 3, "QP?Z is read case-insensitively, wildcard skipped");

	for (const std::string bad : std::vector<std::string>{ "b", "1", "qio", "", std::string(39, 'q'), "XqX" }) {
		bool threw = false;
		try {
			Mode::bech32(bad);
		} catch (const std::runtime_error &) {
			threw = true;
		}
		// X is the bech32 character x, not a wildcard, so XqX is a valid mask.
		check(threw == (bad != "XqX"), "Mode::bech32(\"" + bad + "\") " + (threw ? "threw" : "did not throw"));
	}
}

int main(int argc, char ** argv) {
	const size_t cases = argc > 1 ? (size_t)std::atoi(argv[1]) : 4096;

	const ClSetup s = clSetup();

	testHash160(s);
	testChars(s, cases);
	testBech32(s, cases);
	testCount(s, cases);
	testMode();

	std::printf("\n%s\n", g_failures == 0 ? "All tests passed." : "TESTS FAILED.");
	return g_failures == 0 ? 0 : 1;
}
