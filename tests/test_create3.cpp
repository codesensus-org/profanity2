/* test_create3.cpp
 * ================
 * That the CREATE3 kernels land where the factories say a salt deploys to.
 *
 * Each vector runs through the real profanity_create3_score_range kernel, with
 * the real buildCreate2Template and buildCreate3SaltTemplate behind it, in a
 * program built the way profanity.cpp builds one for that salt hash. So under
 * test is the whole agreement: the two preimages the host lays out, where the
 * counter goes in the first, the digest spliced into the second, and the
 * nonce-one CREATE at the end.
 *
 * The expected addresses were worked out off the GPU, from the formulas in
 * create2.hpp. Two of them were also asked of the contracts on mainnet:
 * "abi: CreateX ..." is what CreateX's deployCreate3 returns when that salt is
 * sent from 0x1234...7890, and "packed: ... starting with an address" is what
 * ZeframLou's CREATE3Factory.getDeployed returns for that sender and salt.
 *
 * Build & run (see tests/Makefile), from the repository root:
 *   cd tests && make && cd .. && ./tests/test_create3.x64
 */

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "testutil.hpp"

#include "../kernelargs.hpp"
#include "../Mode.hpp"

static int g_failures = 0;

static std::vector<uint8_t> fromHex(const std::string & s) {
	std::vector<uint8_t> out;
	for (size_t i = 0; i + 1 < s.size(); i += 2) {
		const auto digit = [](const char c) {
			return (uint8_t)(c <= '9' ? c - '0' : (std::tolower(c) - 'a' + 10));
		};
		out.push_back((uint8_t)((digit(s[i]) << 4) | digit(s[i + 1])));
	}
	return out;
}

static std::string toHex(const uint8_t * const bytes, const size_t len) {
	static const char digits[] = "0123456789abcdef";
	std::string out;
	for (size_t i = 0; i < len; ++i) {
		out += digits[bytes[i] >> 4];
		out += digits[bytes[i] & 0xF];
	}
	return out;
}

/* ------------------------------------------------------------------------ */

struct Vector {
	const char * what;
	int saltPrefix;            // 0, 20 (packed) or 32 (abi)
	const char * factory;
	const char * sender;       // what the factory hashes the salt with
	const char * caller;       // the salt's first 20 bytes
	cl_ulong counter;          // its last 8; the 4 between are zero
	const char * proxyHash;
	const char * expected;
	// The salt's last 16 bytes, when fixed: the counter is then bytes 8 to 15
	// and everything in front of it zero. Left out, there is none.
	const char * tail;
};

static const Vector g_vectors[] = {
	{
		"abi: CreateX, the salt starting with its sender",
		32, "ba5ed099633d3b313e4d5f7bdc1305d3c28ba5ed", "1234567890123456789012345678901234567890", "1234567890123456789012345678901234567890", 0x0000000000000abcULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"7beab43824594f420133d966458536667aa1e984",
	},
	{
		"abi: a sender that is not in the salt",
		32, "00000000000000000000000000000000deadbeef", "fedcba9876543210fedcba9876543210fedcba98", "0000000000000000000000000000000000000000", 0x0123456789abcdefULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"1d933ea7bf7160c8f136e50c6e204c51099d1378",
	},
	{
		"packed: CREATE3Factory, a salt of zeros but the counter",
		20, "9fbb3df7c40da2e5a0de984ffe2ccb7c47cd0abf", "1234567890123456789012345678901234567890", "0000000000000000000000000000000000000000", 0x00000000cafebabeULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"afda91eeb78711192850d9a1ebad3d81b10ff7f9",
	},
	{
		"packed: CREATE3Factory, a salt starting with an address",
		20, "9fbb3df7c40da2e5a0de984ffe2ccb7c47cd0abf", "1234567890123456789012345678901234567890", "1234567890123456789012345678901234567890", 0x0000000000000abcULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"c2f63e7c602ab72bb850da8f491f6e10ce6a376a",
	},
	{
		// The one that pins the straddle: the counter crosses lanes five and
		// six of the salt's hash, and every byte of it is different.
		"packed: a counter in every byte",
		20, "00000000000000000000000000000000deadbeef", "1234567890123456789012345678901234567890", "0000000000000000000000000000000000000000", 0xfedcba9876543210ULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"a13ced663e87f02f16fed7e04a07dc4228218381",
	},
	{
		"none: zeros throughout",
		0, "0000000000000000000000000000000000000000", "0000000000000000000000000000000000000000", "0000000000000000000000000000000000000000", 0x0000000000000000ULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"719bcfed239590f6ff1f33d2f196d01295edde1d",
	},
	{
		"none: a factory, a caller and a counter",
		0, "00000000000000000000000000000000deadbeef", "0000000000000000000000000000000000000000", "1234567890123456789012345678901234567890", 0x0123456789abcdefULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"be96199c57587cd403be4336426dce351d388cf1",
	},
	{
		"none: a proxy that is not the usual one",
		0, "00000000000000000000000000000000deadbeef", "0000000000000000000000000000000000000000", "0000000000000000000000000000000000000000", 0x00000000cafebabeULL,
		"bc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a",
		"58c5ec2adc50f00ca33c73514b152ce75bc26bbe",
	},
	// The first was also asked of the 1inch Address NFT on mainnet:
	// addressAndSaltForMagic(0x...cafebabe, 0x1234...7890) returns it.
	{
		"tail: 1inch Address NFT, magic 0x...cafebabe",
		0, "1add4e55eceffd795b01d22203d280c93a2f1dc3", "0000000000000000000000000000000000000000", "0000000000000000000000000000000000000000", 0x00000000cafebabeULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"ce704077095d477a0898b981693cdd4e55e4aa84",
		"6eadd5abaf4022a0b19d52ada089475f",
	},
	{
		"tail: a counter in every byte",
		0, "1add4e55eceffd795b01d22203d280c93a2f1dc3", "0000000000000000000000000000000000000000", "0000000000000000000000000000000000000000", 0xfedcba9876543210ULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"3e87c7c79506db45da4351e5c11a9cd261b8db2c",
		"6eadd5abaf4022a0b19d52ada089475f",
	},
	{
		"tail: with abi hashing on top",
		32, "00000000000000000000000000000000deadbeef", "1234567890123456789012345678901234567890", "0000000000000000000000000000000000000000", 0x0123456789abcdefULL,
		"21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f",
		"f9a982a28e4d7be1378d21d8d1ca19fd358c9ffb",
		"6eadd5abaf4022a0b19d52ada089475f",
	},
};

/* ------------------------------------------------------------------------ */

// The options profanity.cpp adds for a CREATE3 search with this salt hash.
static std::string create3Options(const int saltPrefix, const bool tailed) {
	const size_t counterAt = tailed ? 8 : 24;
	const size_t at = create3SaltCounter((cl_uchar) saltPrefix, counterAt);
	return " -D PROFANITY_CREATE3_SALT_PREFIX=" + std::to_string(saltPrefix)
		+ " -D PROFANITY_CREATE3_SALT_COUNTER_LANE=" + std::to_string(at / 8)
		+ " -D PROFANITY_CREATE3_SALT_COUNTER_SHIFT=" + std::to_string((at % 8) * 8)
		+ " -D PROFANITY_CREATE3_COUNTER_LANE=" + std::to_string((21 + counterAt) / 8)
		+ " -D PROFANITY_CREATE3_COUNTER_SHIFT=" + std::to_string(((21 + counterAt) % 8) * 8);
}

static bool tailed(const Vector & v) {
	return v.tail != NULL && v.tail[0] != '\0';
}

struct Found {
	cl_uint id;
	cl_uint round;
	std::string address;
};

static std::vector<Found> runCreate3Launch(const ClSetup & s, const Vector & v, const cl_ulong counterBase, const size_t globalSize) {
	create2 fixed;
	std::memset(&fixed, 0, sizeof(fixed));

	const auto factory = fromHex(v.factory);
	const auto sender = fromHex(v.sender);
	const auto caller = fromHex(v.caller);
	const auto proxyHash = fromHex(v.proxyHash);

	if (factory.size() != 20 || sender.size() != 20 || caller.size() != 20 || proxyHash.size() != 32) {
		std::fprintf(stderr, "malformed vector: %s\n", v.what);
		std::exit(1);
	}

	std::copy(factory.begin(), factory.end(), fixed.factory);
	std::copy(sender.begin(), sender.end(), fixed.sender);
	std::copy(caller.begin(), caller.end(), fixed.caller);
	std::copy(proxyHash.begin(), proxyHash.end(), fixed.initCodeHash);
	fixed.saltPrefix = (cl_uchar) v.saltPrefix;

	cl_uchar salt[32] = { 0 };
	std::copy(fixed.caller, fixed.caller + 20, salt);

	if (tailed(v)) {
		const auto tail = fromHex(v.tail);
		std::copy(tail.begin(), tail.end(), fixed.saltTail);
		std::copy(tail.begin(), tail.end(), salt + 16);
		fixed.tailed = 1;
	}

	cl_uint words[PROFANITY_CREATE2_WORDS];
	cl_uint saltWords[PROFANITY_CREATE3_SALT_WORDS];
	buildCreate2Template(words, fixed, salt);
	buildCreate3SaltTemplate(saltWords, fixed, salt);

	cl_uchar data1[PROFANITY_MODE_DATA] = { 0 };
	cl_uchar data2[PROFANITY_MODE_DATA] = { 0 };
	data1[0] = 0;
	data2[0] = 15;

	std::vector<result> results(PROFANITY_TEST_MAX_SCORE + 1);
	std::memset(results.data(), 0, results.size() * sizeof(result));

	cl_int err;
	cl_mem resultBuf = clCreateBuffer(s.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, results.size() * sizeof(result), results.data(), &err);
	clCheck(err, "clCreateBuffer(result)");
	cl_mem data1Buf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(data1), data1, &err);
	clCheck(err, "clCreateBuffer(data1)");
	cl_mem data2Buf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(data2), data2, &err);
	clCheck(err, "clCreateBuffer(data2)");
	cl_mem templateBuf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(words), words, &err);
	clCheck(err, "clCreateBuffer(template)");
	cl_mem saltBuf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(saltWords), saltWords, &err);
	clCheck(err, "clCreateBuffer(salt)");

	cl_kernel kernel = clCreateKernel(s.program, "profanity_create3_score_range", &err);
	clCheck(err, "clCreateKernel");

	const cl_uchar scoreMax = 0;
	const cl_uchar bAppend = 1;

	clCheck(clSetKernelArg(kernel, CREATE3_ARG_RESULT, sizeof(cl_mem), &resultBuf), "clSetKernelArg(result)");
	clCheck(clSetKernelArg(kernel, CREATE3_ARG_DATA1, sizeof(cl_mem), &data1Buf), "clSetKernelArg(data1)");
	clCheck(clSetKernelArg(kernel, CREATE3_ARG_DATA2, sizeof(cl_mem), &data2Buf), "clSetKernelArg(data2)");
	clCheck(clSetKernelArg(kernel, CREATE3_ARG_SCORE_MAX, sizeof(cl_uchar), &scoreMax), "clSetKernelArg(scoreMax)");
	clCheck(clSetKernelArg(kernel, CREATE3_ARG_APPEND, sizeof(cl_uchar), &bAppend), "clSetKernelArg(bAppend)");
	clCheck(clSetKernelArg(kernel, CREATE3_ARG_TEMPLATE, sizeof(cl_mem), &templateBuf), "clSetKernelArg(template)");
	clCheck(clSetKernelArg(kernel, CREATE3_ARG_SALT, sizeof(cl_mem), &saltBuf), "clSetKernelArg(salt)");
	clCheck(clSetKernelArg(kernel, CREATE3_ARG_COUNTER_BASE, sizeof(cl_ulong), &counterBase), "clSetKernelArg(counterBase)");

	clCheck(clEnqueueNDRangeKernel(s.queue, kernel, 1, NULL, &globalSize, NULL, 0, NULL, NULL), "clEnqueueNDRangeKernel");
	clCheck(clEnqueueReadBuffer(s.queue, resultBuf, CL_TRUE, 0, results.size() * sizeof(result), results.data(), 0, NULL, NULL), "clEnqueueReadBuffer");
	clCheck(clFinish(s.queue), "clFinish");

	clReleaseKernel(kernel);
	clReleaseMemObject(resultBuf);
	clReleaseMemObject(data1Buf);
	clReleaseMemObject(data2Buf);
	clReleaseMemObject(templateBuf);
	clReleaseMemObject(saltBuf);

	const cl_uint expected = (cl_uint)(globalSize * PROFANITY_TEST_ROUNDS);
	if (results[0].found != expected) {
		std::fprintf(stderr, "the kernel appended %u results, expected %u\n", results[0].found, expected);
		std::exit(1);
	}

	std::vector<Found> found;
	for (cl_uint i = 0; i < expected; ++i) {
		found.push_back({ results[i + 1].foundId, results[i + 1].foundRound, toHex(results[i + 1].foundHash, 20) });
	}
	return found;
}

static std::string runCreate3(const ClSetup & s, const Vector & v, const cl_ulong counter) {
	for (const Found & f : runCreate3Launch(s, v, counter, 1)) {
		if (f.id == 0 && f.round == 0) {
			return f.address;
		}
	}

	std::fprintf(stderr, "the kernel appended no result for round 0\n");
	std::exit(1);
}

// That a launch over several work items hands each the counters
// Dispatcher::report will put the salt back together from, for each salt hash:
// the counter goes somewhere different in every one of them.
static void testCounterMapping(const ClSetup & s, const Vector & v) {
	const cl_ulong base = 0x00000000cafebaf0ULL;
	const size_t items = 5;
	int failures = 0;

	for (const Found & f : runCreate3Launch(s, v, base, items)) {
		const cl_ulong counter = base + (cl_ulong)f.id * PROFANITY_TEST_ROUNDS + f.round;
		if (f.address != runCreate3(s, v, counter)) {
			++failures;
			std::printf("FAIL  [%d] id %u round %u is not counter %llu\n", v.saltPrefix, f.id, f.round, (unsigned long long) counter);
		}
	}

	g_failures += failures;
	if (failures == 0) {
		std::printf("PASS  salt hash %d%s: a launch searches base + id * rounds + round\n", v.saltPrefix, tailed(v) ? ", fixed tail" : "");
	}
}

/* ------------------------------------------------------------------------ */

// A nonce search scores every proxy at each of its first PROFANITY_CREATE3_NONCES
// nonces and says which in foundVariant, as the nonce less one. Many Zeros is
// the factory it is for: these are its own computeAddress(salt, nonce - 1) on
// mainnet for the salt 0x1234...7890 00000000 0000000000000abc, the first and
// last of them asked of the contract itself.
static void testNonces() {
	struct NonceVector { cl_uint nonce; const char * expected; };
	static const NonceVector expected[] = {
		{ 1, "7a2a2837aea7eaa66566208fc4587f1a0236940a" },
		{ 2, "abaf5cd433d2615e522009fe4b0f1fbc23808595" },
		{ 64, "4f70edbb49b5df7c9a6e7e8e033d472fe64bba44" },
		{ 127, "90aab0ed7664c5eed38cab3ccb40af300e8558c0" },
	};
	const int nonces = PROFANITY_CREATE3_MAX_NONCES;

	ClSetup s = clSetup(create3Options(0, false) + " -D PROFANITY_CREATE3_NONCES=" + std::to_string(nonces));

	create2 fixed;
	std::memset(&fixed, 0, sizeof(fixed));
	const auto factory = fromHex("000000000000b361194cfe6312ee3210d53c15aa");
	const auto caller = fromHex("1234567890123456789012345678901234567890");
	const auto proxyHash = fromHex("1decbcf04b355d500cbc3bd83c892545b4df34bd5b2c9d91b9f7f8165e2095c3");
	std::copy(factory.begin(), factory.end(), fixed.factory);
	std::copy(caller.begin(), caller.end(), fixed.caller);
	std::copy(proxyHash.begin(), proxyHash.end(), fixed.initCodeHash);

	cl_uchar salt[32] = { 0 };
	std::copy(fixed.caller, fixed.caller + 20, salt);
	cl_uint words[PROFANITY_CREATE2_WORDS];
	cl_uint saltWords[PROFANITY_CREATE3_SALT_WORDS];
	buildCreate2Template(words, fixed, salt);
	buildCreate3SaltTemplate(saltWords, fixed, salt);

	cl_int err;
	cl_mem templateBuf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(words), words, &err);
	cl_mem saltBuf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(saltWords), saltWords, &err);
	clCheck(err, "clCreateBuffer");

	cl_kernel kernel = clCreateKernel(s.program, "profanity_create3_score_matching", &err);
	clCheck(err, "clCreateKernel");

	int failures = 0;

	// One launch per expected address, masked in full so that only it clears
	// the floor: a launch's PROFANITY_TEST_ROUNDS x 127 addresses would overrun
	// a result buffer of 40 otherwise. What comes back has to be that address,
	// at that nonce, in the round the counter was searched in, and nowhere else.
	for (const NonceVector & e : expected) {
		const Mode mode = Mode::matching(e.expected);

		std::vector<result> results(PROFANITY_TEST_MAX_SCORE + 1);
		std::memset(results.data(), 0, results.size() * sizeof(result));

		cl_mem resultBuf = clCreateBuffer(s.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, results.size() * sizeof(result), results.data(), &err);
		cl_mem data1Buf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(mode.data1), (void *) mode.data1, &err);
		cl_mem data2Buf = clCreateBuffer(s.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(mode.data2), (void *) mode.data2, &err);
		clCheck(err, "clCreateBuffer");

		const cl_uchar scoreMax = 39;
		const cl_uchar bAppend = 1;
		const cl_ulong counterBase = 0x0abc;
		const size_t globalSize = 1;

		clCheck(clSetKernelArg(kernel, CREATE3_ARG_RESULT, sizeof(cl_mem), &resultBuf), "arg");
		clCheck(clSetKernelArg(kernel, CREATE3_ARG_DATA1, sizeof(cl_mem), &data1Buf), "arg");
		clCheck(clSetKernelArg(kernel, CREATE3_ARG_DATA2, sizeof(cl_mem), &data2Buf), "arg");
		clCheck(clSetKernelArg(kernel, CREATE3_ARG_SCORE_MAX, sizeof(cl_uchar), &scoreMax), "arg");
		clCheck(clSetKernelArg(kernel, CREATE3_ARG_APPEND, sizeof(cl_uchar), &bAppend), "arg");
		clCheck(clSetKernelArg(kernel, CREATE3_ARG_TEMPLATE, sizeof(cl_mem), &templateBuf), "arg");
		clCheck(clSetKernelArg(kernel, CREATE3_ARG_SALT, sizeof(cl_mem), &saltBuf), "arg");
		clCheck(clSetKernelArg(kernel, CREATE3_ARG_COUNTER_BASE, sizeof(cl_ulong), &counterBase), "arg");

		clCheck(clEnqueueNDRangeKernel(s.queue, kernel, 1, NULL, &globalSize, NULL, 0, NULL, NULL), "clEnqueueNDRangeKernel");
		clCheck(clEnqueueReadBuffer(s.queue, resultBuf, CL_TRUE, 0, results.size() * sizeof(result), results.data(), 0, NULL, NULL), "clEnqueueReadBuffer");

		clReleaseMemObject(resultBuf);
		clReleaseMemObject(data1Buf);
		clReleaseMemObject(data2Buf);

		const result & r = results[1];
		if (results[0].found != 1 || r.foundRound != 0 || r.foundVariant + 1 != e.nonce || toHex(r.foundHash, 20) != e.expected) {
			++failures;
			std::printf("FAIL  nonce %u: %u result(s), the first round %u nonce %u at 0x%s\n      expected 0x%s\n",
				e.nonce, results[0].found, r.foundRound, r.foundVariant + 1, toHex(r.foundHash, 20).c_str(), e.expected);
		}
	}

	clReleaseKernel(kernel);
	clReleaseMemObject(templateBuf);
	clReleaseMemObject(saltBuf);
	clReleaseProgram(s.program);
	clReleaseCommandQueue(s.queue);
	clReleaseContext(s.context);

	g_failures += failures;
	if (failures == 0) {
		std::printf("PASS  nonces: Many Zeros at proxy nonces 1, 2, 64 and 127, each found once where it belongs\n");
	}
}

int main() {
	struct Build { int prefix; bool tailed; };
	static const Build builds[] = { { 0, false }, { 20, false }, { 32, false }, { 0, true }, { 32, true } };

	for (const Build & build : builds) {
		ClSetup s = clSetup(create3Options(build.prefix, build.tailed));
		bool mapped = false;

		for (const Vector & v : g_vectors) {
			if (v.saltPrefix != build.prefix || tailed(v) != build.tailed) {
				continue;
			}

			if (!mapped) {
				testCounterMapping(s, v);
				mapped = true;
			}

			const std::string got = runCreate3(s, v, v.counter);
			if (got == v.expected) {
				std::printf("PASS  %s\n", v.what);
			} else {
				++g_failures;
				std::printf("FAIL  %s\n      got      0x%s\n      expected 0x%s\n", v.what, got.c_str(), v.expected);
			}
		}

		clReleaseProgram(s.program);
		clReleaseCommandQueue(s.queue);
		clReleaseContext(s.context);
	}

	testNonces();

	std::printf("\n%s\n", g_failures ? "FAILED" : "all CREATE3 vectors reproduced");
	return g_failures ? 1 : 0;
}
