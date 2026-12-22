#ifndef HPP_MODE
#define HPP_MODE

#include <string>

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

// What a mode hands the scoring kernel. Wide enough for one entry per address
// nibble, plus the one that marks where a mask shorter than an address ends.
#define PROFANITY_MODE_DATA 41

enum HashTarget {
	ADDRESS,
	CONTRACT,
	CREATE2,
	CREATE3,
	BITCOIN,
	HASH_TARGET_COUNT
};

class Mode {
	private:
		Mode();

	public:
		static Mode matching(const std::string strHex);
		static Mode range(const cl_uchar min, const cl_uchar max);
		static Mode leading(const char charLeading);
		static Mode leadingRange(const cl_uchar min, const cl_uchar max);
		static Mode mirror();

		static Mode benchmark();
		static Mode zeros();
		static Mode zeroBytes();
		static Mode letters();
		static Mode numbers();
		static Mode doubles();

		// Bitcoin native SegWit: the thirty-eight characters after "bc1q",
		// in bech32's alphabet rather than hex. See bitcoin.hpp.
		static Mode bech32(const std::string strMask);
		static Mode bech32Count(const char charCounted);

		std::string name;

		// The scoring function this mode grades an address with, named as the
		// kernels spell it — "matching", "leading", and so on. Which kernel
		// actually runs it depends on where the address being graded comes
		// from as well, so the name of one is built rather than stored: see
		// kernelName().
		std::string scorer;

		HashTarget target;

		// Whether a bech32 scorer has to work out the checksum, which is the
		// last six characters of an address: only when the pattern can reach
		// them. A prefix never does, and is spared about a sixth of the hashing
		// that the checksum would otherwise add to every address it grades.
		bool bech32Checksum;

		// Whether this mode reads an address the way a Bitcoin search writes
		// it, which is the only target it makes sense against.
		bool isBech32() const;
		// CREATE2 and CREATE3: a search over salts, with no key or point in it.
		bool isSaltSearch() const;
		// Address, Contract, ...
		std::string transformName() const;

		// The kernel that grades this mode against this target.
		std::string kernelName() const;

		cl_uchar data1[PROFANITY_MODE_DATA];
		cl_uchar data2[PROFANITY_MODE_DATA];
		cl_uchar score;
};

#endif /* HPP_MODE */
