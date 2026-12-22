/* test_results.cpp
 * ================
 * Runs the real profanity2 binary and checks every result it prints: that the
 * printed private key leads to the printed address, and that the printed score
 * is that address's real score.
 *
 * The other tests drive kernels directly and never go through the dispatcher,
 * so they cannot see what the host does between launches. That is where
 * 02637fc went wrong. It moved the iterate kernel's scoreMax from argument 6 to
 * 5, but handleResult went on raising the bar at 6, which is bAppend. From the
 * first improving result on, the kernel appended hashes to the result buffer
 * instead of filing them by score, and the host read slot 40 as a score of 40.
 * A run printed one real result and then, under a second, "Score: 40" for an
 * address with one leading zero (see ../kernelargs.hpp). This test fails on
 * that build on its second result line.
 *
 * The search is for leading zeros from the public key G, whose private key is
 * 1, so the key behind a printed scalar s is 1 + s, transformed as the variant
 * the line names says (types.hpp). Each one is checked on the curve side: the
 * point (1 + s)G, negated and/or mapped through the endomorphism (x, y) ->
 * (βx, y) to match the variant, hashed into an address.
 *
 * Two runs, both with all six variants:
 *   1. Best-so-far reporting. Needs at least two results, strictly rising
 *      scores, and every one verified.
 *   2. A --min-score floor, which takes the append path on purpose. Every line
 *      has to verify and score at or above the floor.
 *
 * Usage, from the repository root once the binary is built:
 *   ./tests/test_results.x64 [seconds per run] [extra profanity2 arguments...]
 * Without extra arguments it adds --cpu when there is no OpenCL GPU, so it runs
 * on PoCL as it is.
 */

#include <cstdio>
#include <cstdlib>
#include <regex>
#include <string>
#include <sys/wait.h>
#include <vector>

#include "testutil.hpp"

/* ------------------------------------------------------------------------ */
/* Keccak-256, the pre-standard padding Ethereum uses                        */
/* ------------------------------------------------------------------------ */

static uint64_t rotl64(const uint64_t x, const int n) {
	return n == 0 ? x : (x << n) | (x >> (64 - n));
}

static void keccakF(uint64_t a[25]) {
	static const uint64_t rc[24] = {
		0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
		0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
		0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
		0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
		0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
		0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
	};
	static const int rot[25] = { 0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14 };

	for (int round = 0; round < 24; ++round) {
		uint64_t c[5], b[25];
		for (int x = 0; x < 5; ++x) {
			c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
		}
		for (int x = 0; x < 5; ++x) {
			const uint64_t d = c[(x + 4) % 5] ^ rotl64(c[(x + 1) % 5], 1);
			for (int y = 0; y < 25; y += 5) {
				a[x + y] ^= d;
			}
		}
		for (int x = 0; x < 5; ++x) {
			for (int y = 0; y < 5; ++y) {
				b[y + 5 * ((2 * x + 3 * y) % 5)] = rotl64(a[x + 5 * y], rot[x + 5 * y]);
			}
		}
		for (int i = 0; i < 25; i += 5) {
			for (int x = 0; x < 5; ++x) {
				a[i + x] = b[i + x] ^ (~b[i + (x + 1) % 5] & b[i + (x + 2) % 5]);
			}
		}
		a[0] ^= rc[round];
	}
}

// Messages shorter than the 136 byte rate only, which a public key is.
static std::vector<uint8_t> keccak256(const std::vector<uint8_t> & message) {
	uint8_t block[136] = { 0 };
	std::copy(message.begin(), message.end(), block);
	block[message.size()] ^= 0x01;
	block[135] ^= 0x80;

	uint64_t a[25] = { 0 };
	for (int i = 0; i < 17; ++i) {
		for (int j = 0; j < 8; ++j) {
			a[i] |= (uint64_t)block[8 * i + j] << (8 * j);
		}
	}
	keccakF(a);

	std::vector<uint8_t> out(32);
	for (int i = 0; i < 32; ++i) {
		out[i] = (uint8_t)(a[i / 8] >> (8 * (i % 8)));
	}
	return out;
}

/* ------------------------------------------------------------------------ */
/* secp256k1, affine and slow, on testutil's reference arithmetic mod p      */
/* ------------------------------------------------------------------------ */

static const mp_number g_zero = { { 0 } };
static const mp_number g_one = { { 1 } };
static const mp_number g_gx = { { 0x16f81798, 0x59f2815b, 0x2dce28d9, 0x029bfcdb, 0xce870b07, 0x55a06295, 0xf9dcbbac, 0x79be667e } };
static const mp_number g_gy = { { 0xfb10d4b8, 0x9c47d08f, 0xa6855419, 0xfd17b448, 0x0e1108a8, 0x5da4fbfc, 0x26a3c465, 0x483ada77 } };
static const mp_number g_beta = { { 0x719501ee, 0xc1396c28, 0x12f58995, 0x9cf04975, 0xac3434e9, 0x6e64479e, 0x657c0710, 0x7ae96a2b } };

static mp_number modAdd(const mp_number & a, const mp_number & b) {
	mp_number r;
	uint64_t carry = 0;
	for (int i = 0; i < MP_NWORDS; ++i) {
		const uint64_t t = (uint64_t)a.d[i] + b.d[i] + carry;
		r.d[i] = (uint32_t)t;
		carry = t >> 32;
	}
	if (carry || mpGte(r, g_p)) {
		mpSub(r, g_p);
	}
	return r;
}

// a - b wraps mod 2^256 when b is the larger, and adding p back wraps the same
// way out again, leaving a - b + p, which is in range.
static mp_number modSub(const mp_number & a, const mp_number & b) {
	mp_number r = a;
	mpSub(r, b);
	if (!mpGte(a, b)) {
		uint64_t carry = 0;
		for (int i = 0; i < MP_NWORDS; ++i) {
			const uint64_t t = (uint64_t)r.d[i] + g_p.d[i] + carry;
			r.d[i] = (uint32_t)t;
			carry = t >> 32;
		}
	}
	return r;
}

// Fermat: a^(p - 2)
static mp_number modInv(const mp_number & a) {
	mp_number e = g_p;
	mp_number two = { { 2 } };
	mpSub(e, two);

	mp_number r = g_one;
	for (int bit = 255; bit >= 0; --bit) {
		r = refMulModP(r, r);
		if ((e.d[bit / 32] >> (bit % 32)) & 1) {
			r = refMulModP(r, a);
		}
	}
	return r;
}

struct Point {
	mp_number x, y;
	bool infinity;
};

static Point pointAdd(const Point & p, const Point & q) {
	if (p.infinity) return q;
	if (q.infinity) return p;

	mp_number lambda;
	if (mpEqual(p.x, q.x)) {
		if (!mpEqual(p.y, q.y) || mpEqual(p.y, g_zero)) {
			return Point { g_zero, g_zero, true };
		}
		const mp_number x2 = refMulModP(p.x, p.x);
		lambda = refMulModP(modAdd(modAdd(x2, x2), x2), modInv(modAdd(p.y, p.y)));
	} else {
		lambda = refMulModP(modSub(q.y, p.y), modInv(modSub(q.x, p.x)));
	}

	Point r;
	r.infinity = false;
	r.x = modSub(modSub(refMulModP(lambda, lambda), p.x), q.x);
	r.y = modSub(refMulModP(lambda, modSub(p.x, r.x)), p.y);
	return r;
}

static Point scalarMul(const mp_number & k) {
	Point r = { g_zero, g_zero, true };
	Point g = { g_gx, g_gy, false };
	for (int bit = 255; bit >= 0; --bit) {
		r = pointAdd(r, r);
		if ((k.d[bit / 32] >> (bit % 32)) & 1) {
			r = pointAdd(r, g);
		}
	}
	return r;
}

static std::string addressOf(const Point & p) {
	std::vector<uint8_t> pub(64);
	for (int i = 0; i < 32; ++i) {
		pub[i] = (uint8_t)(p.x.d[7 - i / 4] >> (8 * (3 - i % 4)));
		pub[32 + i] = (uint8_t)(p.y.d[7 - i / 4] >> (8 * (3 - i % 4)));
	}
	const std::vector<uint8_t> hash = keccak256(pub);

	static const char digits[] = "0123456789abcdef";
	std::string out;
	for (int i = 12; i < 32; ++i) {
		out += digits[hash[i] >> 4];
		out += digits[hash[i] & 0xF];
	}
	return out;
}

static mp_number fromHex(const std::string & hex) {
	mp_number r = g_zero;
	for (size_t i = 0; i < 64; ++i) {
		const char c = hex[i];
		const uint32_t v = (uint32_t)(c <= '9' ? c - '0' : c - 'a' + 10);
		const size_t bit = 4 * (63 - i);
		r.d[bit / 32] |= v << (bit % 32);
	}
	return r;
}

// The address behind a printed line, worked out from scratch: 1 + s times G,
// then the variant's map applied to the point rather than to the scalar, which
// is the same thing and needs no arithmetic mod n.
static bool expectedAddress(const std::string & variant, const std::string & scalarHex, std::string & address) {
	mp_number k = fromHex(scalarHex);
	for (int i = 0; i < MP_NWORDS && ++k.d[i] == 0; ++i) {
	}

	Point p = scalarMul(k);

	const bool negated = variant.size() > 7 && variant.compare(variant.size() - 7, 7, "Negated") == 0;
	const std::string base = negated ? variant.substr(0, variant.size() - 7) : variant;

	if (base == "PrivateLambda") {
		p.x = refMulModP(p.x, g_beta);
	} else if (base == "PrivateLambda2") {
		p.x = refMulModP(refMulModP(p.x, g_beta), g_beta);
	} else if (base != "Private") {
		return false;
	}

	if (negated) {
		p.y = modSub(g_zero, p.y);
	}

	address = addressOf(p);
	return true;
}

static int leadingZeros(const std::string & address) {
	int n = 0;
	while (n < (int)address.size() && address[n] == '0') {
		++n;
	}
	return n;
}

/* ------------------------------------------------------------------------ */
/* Running the binary                                                        */
/* ------------------------------------------------------------------------ */

struct Line {
	int score;
	std::string variant, scalar, address;
};

static std::string findBinary() {
	for (const char * const path : { "./profanity2.x64", "../profanity2.x64" }) {
		if (FILE * f = std::fopen(path, "rb")) {
			std::fclose(f);
			return path;
		}
	}
	std::printf("FAIL profanity2.x64 not found; build it and run this from the repository root\n");
	std::exit(1);
}

static bool hasGpu() {
	cl_uint numPlatforms = 0;
	if (clGetPlatformIDs(0, NULL, &numPlatforms) != CL_SUCCESS || numPlatforms == 0) {
		return false;
	}
	std::vector<cl_platform_id> platforms(numPlatforms);
	clGetPlatformIDs(numPlatforms, platforms.data(), NULL);
	for (cl_platform_id platform : platforms) {
		cl_uint n = 0;
		if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, NULL, &n) == CL_SUCCESS && n > 0) {
			return true;
		}
	}
	return false;
}

// Results go to stdout and the speed ticker to stderr, which is dropped. The
// search never ends by itself, so timeout(1) ends it with SIGINT.
static std::vector<Line> run(const std::string & args, const int seconds, int & failures) {
	const std::string command = "timeout -s INT " + std::to_string(seconds) + " " + args + " 2>/dev/null";
	std::printf("$ %s\n", command.c_str());
	std::fflush(stdout);

	FILE * pipe = popen(command.c_str(), "r");
	if (!pipe) {
		std::printf("FAIL could not start the binary\n");
		std::exit(1);
	}

	std::string output;
	char buffer[4096];
	size_t got;
	while ((got = std::fread(buffer, 1, sizeof(buffer), pipe)) > 0) {
		output.append(buffer, got);
	}
	const int status = pclose(pipe);

	// 124 is timeout(1) having had to stop it, which is the expected way out.
	if (!WIFEXITED(status) || WEXITSTATUS(status) != 124) {
		std::printf("FAIL the binary exited by itself (status %d) before the run's %d s were up:\n%s\n", status, seconds, output.c_str());
		++failures;
	}

	static const std::regex result("Score: *([0-9]+) ([A-Za-z0-9]+): 0x([0-9a-f]{64}) Address: 0x([0-9a-f]{40})");
	static const std::regex error("error:[^\r\n]*");

	std::vector<Line> lines;
	for (std::sregex_iterator it(output.begin(), output.end(), result), end; it != end; ++it) {
		lines.push_back(Line { std::stoi((*it)[1]), (*it)[2], (*it)[3], (*it)[4] });
	}
	for (std::sregex_iterator it(output.begin(), output.end(), error), end; it != end; ++it) {
		std::printf("FAIL the binary reported: %s\n", it->str().c_str());
		++failures;
	}

	return lines;
}

// Every line's score against its address's, and its key against its address.
// Only the first `keysToCheck` keys, since a scalar multiplication here takes a
// few milliseconds and a GPU at a low floor prints far more lines than that.
static void verify(const std::vector<Line> & lines, const size_t keysToCheck, int & failures) {
	for (size_t i = 0; i < lines.size(); ++i) {
		const Line & l = lines[i];
		const int real = leadingZeros(l.address);

		std::string expected;
		const bool keyChecked = i < keysToCheck;
		const bool known = !keyChecked || expectedAddress(l.variant, l.scalar, expected);
		const bool keyOk = !keyChecked || (known && expected == l.address);

		std::printf("  Score %2d %-22s 0x%s  real score %2d%s\n", l.score, l.variant.c_str(), l.address.c_str(), real,
			!keyChecked ? "" : keyOk ? ", key verified" : !known ? ", UNKNOWN VARIANT" : ", KEY MISMATCH");

		if (real != l.score) {
			std::printf("FAIL printed score %d for an address whose score is %d\n", l.score, real);
			++failures;
		}
		if (!keyOk) {
			std::printf("FAIL %s 0x%s does not lead to 0x%s%s%s\n", l.variant.c_str(), l.scalar.c_str(), l.address.c_str(),
				known ? "; it leads to 0x" : "", expected.c_str());
			++failures;
		}
	}
}

int main(int argc, char ** argv) {
	const int seconds = argc > 1 ? std::atoi(argv[1]) : 12;
	std::string extra;
	for (int i = 2; i < argc; ++i) {
		extra += std::string(" ") + argv[i];
	}
	if (argc <= 2 && !hasGpu()) {
		extra = " --cpu";
	}

	const std::string base = findBinary() + extra
		+ " --leading 0 -V 6 -I 256"
		+ " -z 79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8";

	int failures = 0;

	// 1. Best so far: the bar rises with every result, which is what puts the
	// dispatcher's handleResult in the path between one launch and the next.
	{
		const std::vector<Line> lines = run(base, seconds, failures);
		verify(lines, lines.size(), failures);

		if (lines.size() < 2) {
			std::printf("FAIL %zu result(s) in %d s; at least two are needed to see the bar move\n", lines.size(), seconds);
			++failures;
		}
		for (size_t i = 1; i < lines.size(); ++i) {
			if (lines[i].score <= lines[i - 1].score) {
				std::printf("FAIL score %d reported after %d; each result has to beat the last\n", lines[i].score, lines[i - 1].score);
				++failures;
			}
		}
	}

	// 2. A floor: the append path, where the bar never moves.
	{
		const int floor = 5;
		const std::vector<Line> lines = run(base + " --min-score " + std::to_string(floor), seconds / 2 > 0 ? seconds / 2 : 1, failures);
		verify(lines, 20, failures);

		if (lines.empty()) {
			std::printf("FAIL no results at or above --min-score %d\n", floor);
			++failures;
		}
		for (const Line & l : lines) {
			if (l.score < floor) {
				std::printf("FAIL score %d reported under --min-score %d\n", l.score, floor);
				++failures;
			}
		}
	}

	std::printf("%s\n", failures ? "FAIL" : "PASS");
	return failures ? 1 : 0;
}
