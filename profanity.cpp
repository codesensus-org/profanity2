#include <cctype>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <map>
#include <set>

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.h>
#include <OpenCL/cl_ext.h> // Included to get topology to get an actual unique identifier per device
#else
#include <CL/cl.h>
#include <CL/cl_ext.h> // Included to get topology to get an actual unique identifier per device
#endif

#define CL_DEVICE_PCI_BUS_ID_NV  0x4008
#define CL_DEVICE_PCI_SLOT_ID_NV 0x4009

#include "Dispatcher.hpp"
#include "ArgParser.hpp"
#include "Mode.hpp"
#include "help.hpp"

std::string readFile(const char * const szFilename)
{
	std::ifstream in(szFilename, std::ios::in | std::ios::binary);
	std::ostringstream contents;
	contents << in.rdbuf();
	return contents.str();
}

std::vector<cl_device_id> getAllDevices(cl_device_type deviceType = CL_DEVICE_TYPE_GPU) {
	std::vector<cl_device_id> vDevices;

	const char * const what = deviceType == CL_DEVICE_TYPE_CPU ? "CPU" : "GPU";

	cl_uint platformIdCount = 0;
	cl_int err = clGetPlatformIDs(0, NULL, &platformIdCount);
	if (err != CL_SUCCESS || platformIdCount == 0) {
		std::cerr << "warning: no OpenCL platforms found, err = " << err << std::endl;
		return vDevices;
	}

	std::vector<cl_platform_id> platformIds(platformIdCount);
	err = clGetPlatformIDs(platformIdCount, platformIds.data(), NULL);
	if (err != CL_SUCCESS) {
		std::cerr << "warning: failed to enumerate OpenCL platforms, err = " << err << std::endl;
		return vDevices;
	}

	for (auto it = platformIds.cbegin(); it != platformIds.cend(); ++it) {
		cl_uint countDevice = 0;

		err = clGetDeviceIDs(*it, deviceType, 0, NULL, &countDevice);
		if (err != CL_SUCCESS || countDevice == 0) {
			char platformName[256] = {0};
			clGetPlatformInfo(*it, CL_PLATFORM_NAME, sizeof(platformName), platformName, NULL);
			std::cerr << "warning: skipping OpenCL platform with no usable " << what << " devices: "
			          << platformName << ", err = " << err << std::endl;
			continue;
		}

		std::vector<cl_device_id> deviceIds(countDevice);
		err = clGetDeviceIDs(*it, deviceType, countDevice, deviceIds.data(), &countDevice);
		if (err != CL_SUCCESS) {
			char platformName[256] = {0};
			clGetPlatformInfo(*it, CL_PLATFORM_NAME, sizeof(platformName), platformName, NULL);
			std::cerr << "warning: failed to get " << what << " devices from platform: "
			          << platformName << ", err = " << err << std::endl;
			continue;
		}

		std::copy(deviceIds.begin(), deviceIds.end(), std::back_inserter(vDevices));
	}

	return vDevices;
}

template <typename T, typename U, typename V, typename W>
T clGetWrapper(U function, V param, W param2) {
	T t;
	function(param, param2, sizeof(t), &t, NULL);
	return t;
}

template <typename U, typename V, typename W>
std::string clGetWrapperString(U function, V param, W param2) {
	size_t len;
	function(param, param2, 0, NULL, &len);
	char * const szString = new char[len];
	function(param, param2, len, szString, NULL);
	std::string r(szString);
	delete[] szString;
	return r;
}

template <typename T, typename U, typename V, typename W>
std::vector<T> clGetWrapperVector(U function, V param, W param2) {
	size_t len;
	function(param, param2, 0, NULL, &len);
	len /= sizeof(T);
	std::vector<T> v;
	if (len > 0) {
		T * pArray = new T[len];
		function(param, param2, len * sizeof(T), pArray, NULL);
		for (size_t i = 0; i < len; ++i) {
			v.push_back(pArray[i]);
		}
		delete[] pArray;
	}
	return v;
}

std::vector<std::string> getBinaries(cl_program & clProgram) {
	std::vector<std::string> vReturn;
	auto vSizes = clGetWrapperVector<size_t>(clGetProgramInfo, clProgram, CL_PROGRAM_BINARY_SIZES);
	if (!vSizes.empty()) {
		unsigned char * * pBuffers = new unsigned char *[vSizes.size()];
		for (size_t i = 0; i < vSizes.size(); ++i) {
			pBuffers[i] = new unsigned char[vSizes[i]];
		}

		clGetProgramInfo(clProgram, CL_PROGRAM_BINARIES, vSizes.size() * sizeof(unsigned char *), pBuffers, NULL);
		for (size_t i = 0; i < vSizes.size(); ++i) {
			std::string strData(reinterpret_cast<char *>(pBuffers[i]), vSizes[i]);
			vReturn.push_back(strData);
			delete[] pBuffers[i];
		}

		delete[] pBuffers;
	}

	return vReturn;
}

// FNV-1a, for naming things that need to be told apart rather than kept secret:
// which sources a compiled kernel came from, and which device it was compiled
// for. Only that two different inputs are unlikely to land on the same name.
uint64_t fingerprint(const std::string & s) {
	uint64_t hash = 0xcbf29ce484222325ULL;

	for (const char c : s) {
		hash ^= (uint64_t)(unsigned char)c;
		hash *= 0x100000001b3ULL;
	}

	return hash;
}

unsigned int getUniqueDeviceIdentifier(const cl_device_id & deviceId) {
	// Key the kernel cache on the device MODEL (name + driver), not the PCI slot. The
	// compiled binary is per-architecture, so this makes one cache file serve every
	// identical GPU on the machine and, crucially, be portable between machines with the
	// same GPU -- a prebuilt cache can ship in the image so a fresh host never compiles.
	const std::string name = clGetWrapperString(clGetDeviceInfo, deviceId, CL_DEVICE_NAME);
	const std::string drv  = clGetWrapperString(clGetDeviceInfo, deviceId, CL_DRIVER_VERSION);
	return (unsigned int) fingerprint(name + "|" + drv);
}

template <typename T> bool printResult(const T & t, const cl_int & err) {
	std::cout << ((t == NULL) ? toString(err) : "OK") << std::endl;
	return t == NULL;
}

bool printResult(const cl_int err) {
	std::cout << ((err != CL_SUCCESS) ? toString(err) : "OK") << std::endl;
	return err != CL_SUCCESS;
}

// A compiled kernel is only interchangeable with the source and the build
// options it came from, so both go into the name it is filed under. Keyed on the
// device and the tuning alone — as this was — a cached binary outlives the
// kernels it was built from: an upgrade that changes what the host passes a
// kernel, or what a mode packs into data1, would be answered by a binary
// compiled against the old meaning, and the search would run at full speed
// scoring the wrong thing. A name that no longer matches simply misses, and the
// kernel is compiled again, which is the whole cost of being wrong here.
std::string getDeviceCacheFilename(cl_device_id & d, const uint64_t kernelId) {
	const auto uniqueId = getUniqueDeviceIdentifier(d);

	std::ostringstream ss;
	ss << std::hex << std::setfill('0') << std::setw(16) << kernelId;

	return "cache-opencl." + ss.str() + "." + toString(uniqueId);
}

// A hex argument as the exact number of bytes it has to spell, with the 0x an
// address is usually written with allowed but not required. Nothing is written
// unless the whole of it reads, so a rejected argument leaves no half of itself
// behind for a later check to pass on.
static bool parseHex(const std::string & strHex, cl_uchar * const out, const size_t count) {
	const std::string s = (strHex.size() >= 2 && strHex[0] == '0' && (strHex[1] == 'x' || strHex[1] == 'X'))
		? strHex.substr(2)
		: strHex;

	if (s.size() != count * 2) {
		return false;
	}

	cl_uchar bytes[32];
	if (count > sizeof(bytes)) {
		return false;
	}

	static const std::string hex = "0123456789abcdef";

	for (size_t i = 0; i < count; ++i) {
		const auto indexHi = hex.find((char) std::tolower((unsigned char) s[i * 2]));
		const auto indexLo = hex.find((char) std::tolower((unsigned char) s[i * 2 + 1]));

		if (indexHi == std::string::npos || indexLo == std::string::npos) {
			return false;
		}

		bytes[i] = (cl_uchar)((indexHi << 4) | indexLo);
	}

	std::copy(bytes, bytes + count, out);
	return true;
}

int main(int argc, char * * argv) {
	// THIS LINE WILL LEAD TO A COMPILE ERROR. THIS TOOL SHOULD NOT BE USED, SEE README.

	// ^^ Commented previous line and excluded private key generation out of scope of this project,
	// now it only advances provided public key to a random offset to find vanity address

	try {
		ArgParser argp(argc, argv);
		bool bHelp = false;
		bool bModeBenchmark = false;
		bool bModeZeros = false;
		bool bModeZeroBytes = false;
		bool bModeLetters = false;
		bool bModeNumbers = false;
		std::string strModeLeading;
		std::string strModeMatching;
		std::string strModeBech32;
		std::string strModeBech32Count;
		bool bMineBitcoin = false;
		std::string strPublicKey;
		bool bModeLeadingRange = false;
		bool bModeRange = false;
		bool bModeMirror = false;
		bool bModeDoubles = false;
		int rangeMin = 0;
		int rangeMax = 0;
		std::vector<size_t> vDeviceSkipIndex;
		size_t worksizeLocal = 64;
		size_t worksizeMax = 0; // Will be automatically determined later if not overriden by user
		bool bNoCache = false;
		bool bNoScale = false;
		bool bUseCpu = false;
		size_t inverseSize = 255;
		size_t inverseMultiple = 16384;
		size_t inverseStrip = 0;
		size_t inverseGroup = 0;
		bool bMineContract = false;
		size_t variants = 1;
		size_t rounds = 1;
		std::string strFactory;
		std::string strFactory3;
		std::string strSaltHash;
		std::string strSender;
		std::string strSaltTail;
		size_t nonces = 1;
		std::string strCaller;
		std::string strInitCodeHash;
		int scoreMin = 0;

		argp.addSwitch('h', "help", bHelp);
		argp.addSwitch('0', "benchmark", bModeBenchmark);
		argp.addSwitch('1', "zeros", bModeZeros);
		argp.addSwitch('2', "letters", bModeLetters);
		argp.addSwitch('3', "numbers", bModeNumbers);
		argp.addSwitch('4', "leading", strModeLeading);
		argp.addSwitch('5', "matching", strModeMatching);
		argp.addSwitch('6', "leading-range", bModeLeadingRange);
		argp.addSwitch('7', "range", bModeRange);
		argp.addSwitch('8', "mirror", bModeMirror);
		argp.addSwitch('9', "leading-doubles", bModeDoubles);
		argp.addSwitch('m', "min", rangeMin);
		argp.addSwitch('M', "max", rangeMax);
		argp.addMultiSwitch('s', "skip", vDeviceSkipIndex);
		argp.addSwitch('w', "work", worksizeLocal);
		argp.addSwitch('W', "work-max", worksizeMax);
		argp.addSwitch('n', "no-cache", bNoCache);
		// Leaves a CREATE2 launch exactly the size the flags ask for, which is
		// how the scaling above was calibrated and how it can be measured again.
		argp.addSwitch('\0', "no-auto-scale", bNoScale);
		argp.addSwitch('C', "cpu", bUseCpu);
		argp.addSwitch('i', "inverse-size", inverseSize);
		argp.addSwitch('I', "inverse-multiple", inverseMultiple);
		argp.addSwitch('S', "inverse-strip", inverseStrip);
		argp.addSwitch('G', "inverse-group", inverseGroup);
		argp.addSwitch('c', "contract", bMineContract);
		argp.addSwitch('x', "create2", strFactory);
		argp.addSwitch('\0', "create3", strFactory3);
		argp.addSwitch('\0', "salt-hash", strSaltHash);
		argp.addSwitch('\0', "sender", strSender);
		argp.addSwitch('\0', "salt-tail", strSaltTail);
		argp.addSwitch('\0', "nonces", nonces);
		argp.addSwitch('a', "caller", strCaller);
		argp.addSwitch('k', "init-code-hash", strInitCodeHash);
		argp.addSwitch('z', "publicKey", strPublicKey);
		argp.addSwitch('b', "zero-bytes", bModeZeroBytes);
		argp.addSwitch('r', "min-score", scoreMin);
		argp.addSwitch('V', "variants", variants);
		argp.addSwitch('R', "rounds", rounds);
		argp.addSwitch('B', "bitcoin", bMineBitcoin);
		argp.addSwitch('\0', "bech32", strModeBech32);
		argp.addSwitch('\0', "bech32-count", strModeBech32Count);

		if (!argp.parse()) {
			std::cout << "error: bad arguments, try again :<" << std::endl;
			return 1;
		}

		if (bHelp) {
			std::cout << g_strHelp << std::endl;
			return 0;
		}

		if ((inverseStrip == 0) != (inverseGroup == 0)) {
			std::cout << "error: --inverse-strip and --inverse-group must both be zero (disabled) or both be non-zero" << std::endl;
			return 1;
		}

		// Six is the order of the curve's automorphism group and so the most
		// addresses one point addition can be worth. Refused rather than clamped:
		// a run asked for more than there is would otherwise report a speed for
		// work it never did.
		if (rounds < 1) {
			std::cout << "error: --rounds must be at least 1, got " << rounds << std::endl;
			return 1;
		}

		// Every round a launch does is another chance for the round's results to
		// outnumber the buffer they are appended to, and a floor loose enough to
		// overrun it once will overrun it that many times harder.
		if (rounds > 1 && scoreMin > 0) {
			std::cout << "note: --rounds " << rounds << " with a score floor collects "
				<< rounds << " rounds of results into one buffer of " << PROFANITY_MAX_SCORE
				<< "; raise --min-score if the run warns that it is dropping them" << std::endl;
		}

		if (variants < 1 || variants > 6) {
			std::cout << "error: --variants must be between 1 and 6, got " << variants << std::endl;
			std::cout << "  secp256k1 has six automorphisms and each is worth one address per point;" << std::endl;
			std::cout << "  a seventh would cost a point addition, which is what this is saving." << std::endl;
			return 1;
		}

		if (inverseStrip != 0) {
			const size_t size = inverseSize * inverseMultiple;

			if ((inverseGroup & (inverseGroup - 1)) != 0) {
				std::cout << "error: --inverse-group must be a power of two, got " << inverseGroup << std::endl;
				return 1;
			}

			if (size % (inverseStrip * inverseGroup) != 0) {
				std::cout << "error: --inverse-size * --inverse-multiple (" << size << ") must be a multiple of "
					<< "--inverse-strip * --inverse-group (" << inverseStrip * inverseGroup << ")" << std::endl;
				return 1;
			}
		}

		if (scoreMin < 0 || scoreMin > PROFANITY_MAX_SCORE) {
			std::cout << "error: --min-score must be between 1 and " << PROFANITY_MAX_SCORE << ", got " << scoreMin << std::endl;
			return 1;
		}

		Mode mode = Mode::benchmark();
		if (bModeBenchmark) {
			mode = Mode::benchmark();
		} else if (bModeZeros) {
			mode = Mode::zeros();
		} else if (bModeLetters) {
			mode = Mode::letters();
		} else if (bModeNumbers) {
			mode = Mode::numbers();
		} else if (!strModeLeading.empty()) {
			mode = Mode::leading(strModeLeading.front());
		} else if (!strModeMatching.empty()) {
			mode = Mode::matching(strModeMatching);
		} else if (bModeLeadingRange) {
			mode = Mode::leadingRange(rangeMin, rangeMax);
		} else if (bModeRange) {
			mode = Mode::range(rangeMin, rangeMax);
		} else if(bModeMirror) {
			mode = Mode::mirror();
		} else if (bModeDoubles) {
			mode = Mode::doubles();
		} else if (bModeZeroBytes) {
			mode = Mode::zeroBytes();
		} else if (!strModeBech32.empty()) {
			mode = Mode::bech32(strModeBech32);
		} else if (!strModeBech32Count.empty()) {
			if (strModeBech32Count.size() != 1) {
				std::cout << "error: --bech32-count takes one bech32 character to count" << std::endl;
				return 1;
			}
			mode = Mode::bech32Count(strModeBech32Count.front());
		} else {
			std::cout << g_strHelp << std::endl;
			return 0;
		}
		
		const bool bMineCreate3 = !strFactory3.empty();
		const bool bMineCreate2 = !strFactory.empty() || bMineCreate3;

		// A bech32 pattern only means anything against a bech32 address, so it
		// asks for a Bitcoin search by itself. The other way round is refused
		// rather than guessed at: a hex mode would grade the HASH160 as forty
		// hex characters, which is not how anyone will ever see the address.
		if (mode.isBech32()) {
			bMineBitcoin = true;
		} else if (bMineBitcoin && mode.scorer != "benchmark") {
			std::cout << "error: --bitcoin is searched with --bech32 or --bech32-count, which read the address" << std::endl;
			std::cout << "  as it is written; " << mode.name << " would grade the hash behind it as hex" << std::endl;
			return 1;
		}

		if (bMineBitcoin && (bMineCreate2 || bMineContract)) {
			std::cout << "error: --bitcoin is a key search for a native SegWit address, and has no contract to derive" << std::endl;
			return 1;
		}

		create2 clCreate2;
		std::fill((cl_uchar *) &clCreate2, (cl_uchar *) &clCreate2 + sizeof(clCreate2), cl_uchar(0));

		if (bMineCreate3 && !strFactory.empty()) {
			std::cout << "error: --create2 and --create3 are two different addresses to score, pick one" << std::endl;
			return 1;
		}

		if (!bMineCreate3 && (!strSaltHash.empty() || !strSender.empty() || !strSaltTail.empty() || nonces != 1)) {
			std::cout << "error: --salt-hash, --sender, --salt-tail and --nonces say nothing without --create3" << std::endl;
			return 1;
		}

		if (bMineCreate2) {
			const std::string flag = bMineCreate3 ? "--create3" : "--create2";

			if (bMineContract) {
				std::cout << "error: --contract and " << flag << " are two different addresses to score, pick one" << std::endl;
				return 1;
			}

			if (!parseHex(bMineCreate3 ? strFactory3 : strFactory, clCreate2.factory, sizeof(clCreate2.factory))) {
				std::cout << "error: " << flag << " takes the deploying contract's address, 40 hexadecimal characters" << std::endl;
				return 1;
			}

			// The proxy a CREATE3 factory deploys is nearly always the same
			// sixteen bytes, so its hash is the default rather than a demand.
			if (bMineCreate3 && strInitCodeHash.empty()) {
				strInitCodeHash = PROFANITY_CREATE3_PROXY_HASH;
			}

			if (strInitCodeHash.empty()) {
				std::cout << "error: --create2 needs --init-code-hash, the keccak256 of the init code being deployed" << std::endl;
				return 1;
			}

			if (bMineCreate3) {
				if (strSaltHash.empty() || strSaltHash == "none") {
					clCreate2.saltPrefix = 0;
				} else if (strSaltHash == "packed") {
					clCreate2.saltPrefix = 20;
				} else if (strSaltHash == "abi") {
					clCreate2.saltPrefix = 32;
				} else {
					std::cout << "error: --salt-hash is none, packed or abi, got " << strSaltHash << std::endl;
					return 1;
				}

				if (clCreate2.saltPrefix != 0 && !parseHex(strSender, clCreate2.sender, sizeof(clCreate2.sender))) {
					std::cout << "error: --salt-hash " << strSaltHash << " needs --sender, the address that will call the factory, 40 hexadecimal characters" << std::endl;
					return 1;
				}

				if (!strSaltTail.empty()) {
					if (!parseHex(strSaltTail, clCreate2.saltTail, sizeof(clCreate2.saltTail))) {
						std::cout << "error: --salt-tail takes the salt's last 16 bytes, 32 hexadecimal characters" << std::endl;
						return 1;
					}

					// The counter moves to bytes 8 to 15, which a caller pinned
					// over the first twenty would write over.
					if (!strCaller.empty()) {
						std::cout << "error: --salt-tail and --caller fix overlapping parts of the salt, pick one" << std::endl;
						return 1;
					}

					clCreate2.tailed = 1;
				}

				if (nonces < 1 || nonces > PROFANITY_CREATE3_MAX_NONCES) {
					std::cout << "error: --nonces is between 1 and " << PROFANITY_CREATE3_MAX_NONCES << ", got " << nonces << std::endl;
					return 1;
				}
				clCreate2.nonces = (cl_uchar) nonces;

				if (clCreate2.saltPrefix == 0 && !strSender.empty()) {
					std::cout << "error: --sender is what --salt-hash packed or abi hash the salt with, and the salt is not hashed" << std::endl;
					return 1;
				}
			}

			if (!parseHex(strInitCodeHash, clCreate2.initCodeHash, sizeof(clCreate2.initCodeHash))) {
				std::cout << "error: --init-code-hash must be 64 hexadecimal characters" << std::endl;
				return 1;
			}

			// Left out, the salt's first twenty bytes stay zero, which is what
			// the factories that look at them take to mean anyone may deploy it.
			if (!strCaller.empty() && !parseHex(strCaller, clCreate2.caller, sizeof(clCreate2.caller))) {
				std::cout << "error: --caller takes an address, 40 hexadecimal characters" << std::endl;
				return 1;
			}
		} else {
			if (!strCaller.empty() || !strInitCodeHash.empty()) {
				std::cout << "error: --caller and --init-code-hash say nothing without --create2 or --create3" << std::endl;
				return 1;
			}

			// A CREATE2 search has no key in it: what it varies is the salt,
			// which is public, and the addresses it finds are contracts nobody
			// holds a private key for. So there is nothing for a seed to keep
			// safe and nothing to ask for, and outsourcing such a run is safe
			// for the plainer reason that there is no secret to lose.
			if (strPublicKey.length() == 0) {
				std::cout << "error: this tool requires your public key to derive it's private key security" << std::endl;
				return 1;
			}

			if (strPublicKey.length() != 128) {
				std::cout << "error: public key must be 128 hexademical characters long" << std::endl;
				return 1;
			}
		}

		std::cout << "Mode: " << mode.name << std::endl;

		if (bMineCreate3) {
			mode.target = CREATE3;
		} else if (bMineCreate2) {
			mode.target = CREATE2;
		} else if (bMineBitcoin) {
			mode.target = BITCOIN;
		} else if (bMineContract) {
			mode.target = CONTRACT;
		} else {
			mode.target = ADDRESS;
		}
		std::cout << "Target: " << mode.transformName() << std:: endl;

		if (scoreMin > 0) {
			std::cout << "Reporting: every hash scoring " << scoreMin << " or more, for as long as this runs" << std::endl;
		} else {
			std::cout << "Reporting: each hash that beats the best so far (see --min-score)" << std::endl;
		}

		// Read before the devices are looked at rather than where the compiler
		// needs them, because what a cached binary may be reused for is decided
		// down there and these are what decides it.
		const std::string strKeccak = readFile("keccak.cl");
		const std::string strBitcoin = readFile("bitcoin.cl");
		const std::string strVanity = readFile("profanity.cl");
		const std::string strBuildOptions = "-D PROFANITY_INVERSE_SIZE=" + toString(inverseSize) + " -D PROFANITY_MAX_SCORE=" + toString(PROFANITY_MAX_SCORE)
			+ " -D PROFANITY_INVERSE_STRIP=" + toString(inverseStrip) + " -D PROFANITY_INVERSE_GROUP=" + toString(inverseGroup)
			+ " -D PROFANITY_MODE_DATA=" + toString(PROFANITY_MODE_DATA)
			+ " -D PROFANITY_CREATE2_WORDS=" + toString(PROFANITY_CREATE2_WORDS)
			+ " -D PROFANITY_CREATE2_COUNTER=" + toString(PROFANITY_CREATE2_COUNTER)
			// Where the counter sits in the state the kernel builds, worked
			// out from create2.hpp rather than written down again there.
			+ " -D PROFANITY_CREATE2_COUNTER_LANE=" + toString(PROFANITY_CREATE2_COUNTER_LANE)
			+ " -D PROFANITY_CREATE2_COUNTER_SHIFT=" + toString(PROFANITY_CREATE2_COUNTER_SHIFT)
			// Whether a CREATE3 kernel hashes the salt first, and where its
			// counter lands in that hash when it does.
			+ (mode.target == CREATE3
				? " -D PROFANITY_CREATE3_SALT_PREFIX=" + toString((int) clCreate2.saltPrefix)
					+ " -D PROFANITY_CREATE3_SALT_COUNTER_LANE=" + toString(create3SaltCounter(clCreate2.saltPrefix, saltCounterAt(clCreate2)) / 8)
					+ " -D PROFANITY_CREATE3_SALT_COUNTER_SHIFT=" + toString((create3SaltCounter(clCreate2.saltPrefix, saltCounterAt(clCreate2)) % 8) * 8)
					// And in the proxy's own preimage, past the 0xff and the
					// factory, when the salt goes in unhashed.
					+ " -D PROFANITY_CREATE3_COUNTER_LANE=" + toString((21 + saltCounterAt(clCreate2)) / 8)
					+ " -D PROFANITY_CREATE3_COUNTER_SHIFT=" + toString(((21 + saltCounterAt(clCreate2)) % 8) * 8)
					+ " -D PROFANITY_CREATE3_NONCES=" + toString(create3Nonces(clCreate2))
				: "")
			+ " -D PROFANITY_VARIANTS=" + toString(variants)
			+ " -D PROFANITY_ROUNDS=" + toString(rounds)
			// The hash a point is turned into, and for a bech32 scorer
			// whether the checksum is worth working out. Both are what the
			// kernel is compiled into rather than told at run time, so a
			// cached binary for one is never handed to the other.
			+ (mode.target == BITCOIN ? " -D PROFANITY_BITCOIN=1" : "")
			+ (mode.isBech32() ? std::string(" -D PROFANITY_BECH32_CHECKSUM=") + (mode.bech32Checksum ? "1" : "0") : "")
			// The kernel decides for itself whether to use the inline-PTX
			// multiprecision routines, from a macro only NVIDIA's compiler
			// defines. This carries the way out of that decision across, since
			// the kernel compiler has no other way of hearing about it — it is
			// the host that was built with -DPROFANITY_NO_PTX, not the device.
			// It joins the fingerprint below along with the rest, so a cached
			// binary built the other way is not reused for this one.
#ifdef PROFANITY_NO_PTX
			+ " -D PROFANITY_NO_PTX=1"
#endif
			// Only the scoring kernel this run will enqueue is built. Which one
			// that is has been settled by here — the mode chose the scorer and
			// --create2 or --contract chose the target — and it is the same name
			// Dispatcher asks clCreateKernel for, so naming it twice is the one
			// thing to watch: a program built for one scorer and a dispatcher
			// asking for another fails at kernel creation rather than quietly,
			// which is what kernelName() being the single spelling of it buys.
			//
			// This belongs in the build options rather than anywhere else
			// precisely because a cached binary is filed under a fingerprint of
			// them: a worker that runs a prefix search and then a zero-bytes one
			// wants the second compiled rather than handed the first's binary,
			// and it gets that for free by the name it looks under changing.
			+ (mode.target == CREATE2
				? " -D PROFANITY_CREATE2_SCORER=" + mode.scorer
				: mode.target == CREATE3
				? " -D PROFANITY_CREATE3_SCORER=" + mode.scorer
				: " -D PROFANITY_ITERATE_SCORER=" + mode.scorer)
			;

		const uint64_t kernelId = fingerprint(strKeccak + strBitcoin + strVanity + strBuildOptions);

		// A CPU device instead of the graphics cards, not as well as them: one
		// would contribute a rounding error's worth of hashes to a run with a
		// GPU in it while taking the cores that feed the GPU to do it.
		const cl_device_type deviceType = bUseCpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
		const char * const deviceLabel = bUseCpu ? "CPU" : "GPU";

		std::vector<cl_device_id> vFoundDevices = getAllDevices(deviceType);
		std::vector<cl_device_id> vDevices;
		std::map<cl_device_id, size_t> mDeviceIndex;

		std::vector<std::string> vDeviceBinary;
		std::vector<size_t> vDeviceBinarySize;
		cl_int errorCode;
		bool bUsedCache = false;

		std::cout << "Devices:" << std::endl;
		for (size_t i = 0; i < vFoundDevices.size(); ++i) {
			// Ignore devices in skip index
			if (std::find(vDeviceSkipIndex.begin(), vDeviceSkipIndex.end(), i) != vDeviceSkipIndex.end()) {
				continue;
			}

			cl_device_id & deviceId = vFoundDevices[i];

			const auto strName = clGetWrapperString(clGetDeviceInfo, deviceId, CL_DEVICE_NAME);
			const auto computeUnits = clGetWrapper<cl_uint>(clGetDeviceInfo, deviceId, CL_DEVICE_MAX_COMPUTE_UNITS);
			const auto globalMemSize = clGetWrapper<cl_ulong>(clGetDeviceInfo, deviceId, CL_DEVICE_GLOBAL_MEM_SIZE);
			bool precompiled = false;

			// Check if there's a prebuilt binary for this device and load it
			if(!bNoCache) {
				std::ifstream fileIn(getDeviceCacheFilename(deviceId, kernelId), std::ios::binary);
				if (fileIn.is_open()) {
					vDeviceBinary.push_back(std::string((std::istreambuf_iterator<char>(fileIn)), std::istreambuf_iterator<char>()));
					vDeviceBinarySize.push_back(vDeviceBinary.back().size());
					precompiled = true;
				}
			}

			std::cout << "  " << deviceLabel << i << ": " << strName << ", " << globalMemSize << " bytes available, " << computeUnits << " compute units (precompiled = " << (precompiled ? "yes" : "no") << ")" << std::endl;
			vDevices.push_back(vFoundDevices[i]);
			mDeviceIndex[vFoundDevices[i]] = i;
		}

		if (vDevices.empty()) {
			std::cout << "error: no OpenCL " << deviceLabel << " devices found"
				<< (bUseCpu ? ". Is a CPU OpenCL runtime such as PoCL installed?" : ". Try --cpu to run on the processor instead.") << std::endl;
			return 1;
		}

		std::cout << std::endl;
		std::cout << "Initializing OpenCL..." << std::endl;
		std::cout << "  Creating context..." << std::flush;
		auto clContext = clCreateContext( NULL, vDevices.size(), vDevices.data(), NULL, NULL, &errorCode);
		if (printResult(clContext, errorCode)) {
			return 1;
		}

		cl_program clProgram = NULL;
		bool bBuildFromSource = (vDeviceBinary.size() != vDevices.size());

		// Try the cached compiled binary first. A shipped/prebuilt cache can be
		// stale (e.g. after a GPU driver upgrade), so ANY failure here -- a bad
		// clCreateProgramWithBinary or a clBuildProgram that rejects the binary --
		// falls back to compiling from source instead of aborting the run.
		if (!bBuildFromSource) {
			bUsedCache = true;

			std::cout << "  Loading kernel from binary..." << std::flush;
			const unsigned char * * pKernels = new const unsigned char *[vDevices.size()];
			for (size_t i = 0; i < vDeviceBinary.size(); ++i) {
				pKernels[i] = reinterpret_cast<const unsigned char *>(vDeviceBinary[i].data());
			}

			cl_int * pStatus = new cl_int[vDevices.size()];

			clProgram = clCreateProgramWithBinary(clContext, vDevices.size(), vDevices.data(), vDeviceBinarySize.data(), pKernels, pStatus, &errorCode);
			delete[] pKernels;
			delete[] pStatus;

			if (clProgram == NULL || errorCode != CL_SUCCESS) {
				std::cout << "failed (" << toString(errorCode) << "), recompiling from source" << std::endl;
				if (clProgram) { clReleaseProgram(clProgram); clProgram = NULL; }
				bBuildFromSource = true;
				bUsedCache = false;
			} else {
				std::cout << "OK" << std::endl;
				std::cout << "  Building program..." << std::flush;
				const cl_int resBuild = clBuildProgram(clProgram, vDevices.size(), vDevices.data(), strBuildOptions.c_str(), NULL, NULL);
				if (resBuild != CL_SUCCESS) {
					std::cout << "cached binary rejected (" << toString(resBuild) << "), recompiling from source" << std::endl;
					clReleaseProgram(clProgram);
					clProgram = NULL;
					bBuildFromSource = true;
					bUsedCache = false;
				} else {
					std::cout << "OK" << std::endl;
				}
			}
		}

		if (bBuildFromSource) {
			std::cout << "  Compiling kernel..." << std::flush;
			const char * szKernels[] = { strKeccak.c_str(), strBitcoin.c_str(), strVanity.c_str() };

			clProgram = clCreateProgramWithSource(clContext, sizeof(szKernels) / sizeof(char *), szKernels, NULL, &errorCode);
			if (printResult(clProgram, errorCode)) {
				return 1;
			}

			std::cout << "  Building program..." << std::flush;
			if (printResult(clBuildProgram(clProgram, vDevices.size(), vDevices.data(), strBuildOptions.c_str(), NULL, NULL))) {
#ifdef PROFANITY_DEBUG
				std::cout << std::endl;
				std::cout << "build log:" << std::endl;

				size_t sizeLog;
				clGetProgramBuildInfo(clProgram, vDevices[0], CL_PROGRAM_BUILD_LOG, 0, NULL, &sizeLog);
				char * const szLog = new char[sizeLog];
				clGetProgramBuildInfo(clProgram, vDevices[0], CL_PROGRAM_BUILD_LOG, sizeLog, szLog, NULL);

				std::cout << szLog << std::endl;
				delete[] szLog;
#endif
				return 1;
			}
		}

		// Save binary to improve future start times
		if( !bUsedCache && !bNoCache ) {
			std::cout << "  Saving program..." << std::flush;
			auto binaries = getBinaries(clProgram);
			for (size_t i = 0; i < binaries.size(); ++i) {
				std::ofstream fileOut(getDeviceCacheFilename(vDevices[i], kernelId), std::ios::binary);
				fileOut.write(binaries[i].data(), binaries[i].size());
			}
			std::cout << "OK" << std::endl;
		}

		// A CREATE2 search keeps nothing per work item -- its point buffers are
		// a single element, not one entry each -- so the launch size that -i
		// and -I describe is a memory budget it never spends. Left alone it
		// would run the launch an account search can afford, which is far
		// smaller than the one this path wants: with no inversion and no
		// points, what is left to amortize is the launch itself, and that
		// wants as much work inside it as the card can hold.
		//
		// So the size is scaled here rather than asked for, which is what lets
		// one set of flags be right for every target. It is scaled per compute
		// unit rather than to a fixed number, so the launch lasts about as
		// long on a small card as on a large one -- long enough that its
		// overhead is noise, short enough not to look like a hang.
		// Measured, not assumed: CREATE2 throughput climbs steeply up to about
		// four million work items, is within a percent of its best by sixteen
		// million, and is flat from there to a quarter of a billion. That knee
		// sat in the same place on an RTX 3060, a 4090 and a 5090 -- 28, 128
		// and 170 compute units -- so it is a property of the launch and not
		// of the card, and scaling it per compute unit (which an earlier
		// version of this did) would hand a big card a launch ten times larger
		// than it has any use for.
		//
		// So this is a floor rather than a target. It rescues a launch too
		// small to fill any GPU -- an --inverse-multiple of 4096 costs a 5090
		// 15% -- and leaves everything else alone, which includes every size
		// an account-tuned -I would ever ask for. Nothing here costs memory:
		// a CREATE2 search allocates one element for its point buffers rather
		// than one per work item.
		if (mode.isSaltSearch() && !bNoScale) {
			const size_t floorItems = size_t(1) << 24;
			const size_t before = inverseMultiple;
			while (inverseSize * inverseMultiple < floorItems) {
				inverseMultiple *= 2;
			}

			if (inverseMultiple != before) {
				std::cout << "  A salt search pays no memory per work item, and is slow below about sixteen" << std::endl;
				std::cout << "  million of them, so --inverse-multiple was raised " << before << " -> " << inverseMultiple
					<< " (" << (inverseSize * inverseMultiple) / 1000000 << "M salts" << std::endl;
				std::cout << "  per launch). A larger one is kept as given. --no-auto-scale turns this off." << std::endl;
				std::cout << std::endl;
			}
		}

		std::cout << std::endl;

		Dispatcher d(clContext, clProgram, mode, worksizeMax == 0 ? inverseSize * inverseMultiple : worksizeMax, inverseSize, inverseMultiple, inverseStrip, inverseGroup, (cl_uchar) scoreMin, 0, strPublicKey, clCreate2, variants, rounds);
		for (auto & i : vDevices) {
			d.addDevice(i, worksizeLocal, mDeviceIndex[i]);
		}

		d.run();
		clReleaseContext(clContext);
		return 0;
	} catch (std::runtime_error & e) {
		std::cout << "std::runtime_error - " << e.what() << std::endl;
	} catch (...) {
		std::cout << "unknown exception occured" << std::endl;
	}

	return 1;
}

