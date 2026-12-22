#include "Mode.hpp"
#include "bitcoin.hpp"
#include <algorithm>
#include <stdexcept>

Mode::Mode() : target(ADDRESS), bech32Checksum(false), score(0) {

}

Mode Mode::benchmark() {
	Mode r;
	r.name = "benchmark";
	r.scorer = "benchmark";
	return r;
}

Mode Mode::zeros() {
	Mode r = range(0, 0);
	r.name = "zeros";
	return r;
}

static std::string::size_type hexValueNoException(char c) {
	if (c >= 'A' && c <= 'F') {
		c -= 'A' - 'a';
	}

	const std::string hex = "0123456789abcdef";
	const std::string::size_type ret = hex.find(c);
	return ret;
}

static std::string::size_type hexValue(char c) {
	const std::string::size_type ret = hexValueNoException(c);
	if(ret == std::string::npos) {
		throw std::runtime_error("bad hex value");
	}

	return ret;
}

Mode Mode::matching(const std::string strHex) {
	Mode r;
	r.name = "matching";
	r.scorer = "matching";

	if (strHex.size() > 40) {
		throw std::runtime_error("hex mask must be at most 40 characters, got " + std::to_string(strHex.size()));
	}

	std::fill( r.data1, r.data1 + sizeof(r.data1), cl_uchar(0) );
	std::fill( r.data2, r.data2 + sizeof(r.data2), cl_uchar(0) );

	// The pinned nibbles alone, in the order they were written: data1 holds where
	// in the mask each one sits and data2 holds what it is. Wildcards are left
	// out rather than stored as gaps, so the kernel's inner loop is as long as
	// the pattern the caller actually asked for and not as long as the mask they
	// padded it into — which for an anchored search is most of 40 characters of
	// nothing. The last entry of each array carries what the list itself cannot:
	// how many pinned nibbles there are, and how long the mask was.
	//
	// The length is what decides where the mask may sit. One filling all 40
	// characters has a single placement and stays where it is written; a shorter
	// one is looked for at every offset it could sit at, so padding with
	// wildcards is how a caller anchors a pattern. That distinction is why the
	// length has to be kept even though the padding itself is dropped here.
	cl_uchar pinned = 0;

	for( size_t i = 0; i < strHex.size(); ++i ) {
		const auto index = hexValueNoException(strHex[i]);

		if (index == std::string::npos) {
			continue;
		}

		r.data1[pinned] = static_cast<cl_uchar>(i);
		r.data2[pinned] = static_cast<cl_uchar>(index);
		++pinned;
	}

	r.data1[PROFANITY_MODE_DATA - 1] = pinned;
	r.data2[PROFANITY_MODE_DATA - 1] = static_cast<cl_uchar>(strHex.size());

	return r;
}

Mode Mode::leading(const char charLeading) {

	Mode r;
	r.name = "leading";
	r.scorer = "leading";
	r.data1[0] = static_cast<cl_uchar>(hexValue(charLeading));
	return r;
}

Mode Mode::range(const cl_uchar min, const cl_uchar max) {
	Mode r;
	r.name = "range";
	// A range of one character is a count of it, and counting is a question the
	// whole address can be asked at once rather than character by character. A
	// range spanning several has to be asked the slow way. --zeros comes through
	// here as range(0, 0) and so takes the quick kernel too.
	r.scorer = (min == max) ? "rangeequal" : "range";
	r.data1[0] = min;
	r.data2[0] = max;
	return r;
}

Mode Mode::zeroBytes() {
	Mode r;
	r.name = "zeroBytes";
	r.scorer = "zerobytes";
	return r;
}

Mode Mode::letters() {
	Mode r = range(10, 15);
	r.name = "letters";
	return r;
}

Mode Mode::numbers() {
	Mode r = range(0, 9);
	r.name = "numbers";
	return r;
}

std::string Mode::transformName() const {
	switch (this->target) {
		case ADDRESS:
			return "Address";
		case CONTRACT:
			return "Contract";
		case CREATE2:
			return "Create2";
		case CREATE3:
			return "Create3";
		case BITCOIN:
			return "Bitcoin";
		default:
			throw "No name for target";
	}
}

// An account address and the contract it deploys at nonce zero come out of the
// same point iteration and differ only in whether a second hash is taken, which
// is a flag the one kernel reads. A CREATE2 address has no point arithmetic
// behind it at all — the search runs over salts, and there is no key in it — so
// it is a kernel of its own rather than another flag on that one.
std::string Mode::kernelName() const {
	const std::string prefix = (this->target == CREATE2)
		? "profanity_create2_score_"
		: (this->target == CREATE3)
		? "profanity_create3_score_"
		: "profanity_iterate_score_";

	return prefix + this->scorer;
}

bool Mode::isSaltSearch() const {
	return this->target == CREATE2 || this->target == CREATE3;
}

Mode Mode::leadingRange(const cl_uchar min, const cl_uchar max) {
	Mode r;
	r.name = "leadingrange";
	r.scorer = "leadingrange";
	r.data1[0] = min;
	r.data2[0] = max;
	return r;
}

Mode Mode::mirror() {
	Mode r;
	r.name = "mirror";
	r.scorer = "mirror";
	return r;
}

Mode Mode::doubles() {
	Mode r;
	r.name = "doubles";
	r.scorer = "doubles";
	return r;
}

// The same encoding as Mode::matching, over bech32 characters: the pinned ones
// alone in data1 and data2, their count and the mask's length in the last
// entry of each. A mask of all thirty-eight characters is anchored where it is
// written and a shorter one floats, as for hex.
Mode Mode::bech32(const std::string strMask) {
	Mode r;
	r.name = "bech32";
	r.scorer = "bech32";

	if (strMask.empty() || strMask.size() > PROFANITY_BECH32_CHARS) {
		throw std::runtime_error("bech32 mask must be 1 to " + std::to_string(PROFANITY_BECH32_CHARS) + " characters, got " + std::to_string(strMask.size()));
	}

	std::fill(r.data1, r.data1 + sizeof(r.data1), cl_uchar(0));
	std::fill(r.data2, r.data2 + sizeof(r.data2), cl_uchar(0));

	cl_uchar pinned = 0;
	size_t lastPinned = 0;

	for (size_t i = 0; i < strMask.size(); ++i) {
		if (bech32Wildcard(strMask[i])) {
			continue;
		}

		const int value = bech32Value(strMask[i]);
		if (value < 0) {
			throw std::runtime_error(std::string("'") + strMask[i] + "' is not a bech32 character: the alphabet is " + g_bech32Charset + " (no 1, b, i or o), and ? is a wildcard");
		}

		r.data1[pinned] = static_cast<cl_uchar>(i);
		r.data2[pinned] = static_cast<cl_uchar>(value);
		lastPinned = i;
		++pinned;
	}

	r.data1[PROFANITY_MODE_DATA - 1] = pinned;
	r.data2[PROFANITY_MODE_DATA - 1] = static_cast<cl_uchar>(strMask.size());

	// Anchored, the mask reaches the checksum only if it pins something there.
	// Floating, it can be slid as far as the end, so it always can.
	r.bech32Checksum = (strMask.size() < PROFANITY_BECH32_CHARS) || (pinned > 0 && lastPinned >= PROFANITY_BECH32_DATA_CHARS);

	return r;
}

// Counting is over all thirty-eight characters, checksum included: those are
// in the address as much as any.
Mode Mode::bech32Count(const char charCounted) {
	const int value = bech32Value(charCounted);
	if (value < 0) {
		throw std::runtime_error(std::string("'") + charCounted + "' is not a bech32 character: the alphabet is " + g_bech32Charset);
	}

	Mode r;
	r.name = "bech32count";
	r.scorer = "bech32count";
	r.data1[0] = static_cast<cl_uchar>(value);
	r.bech32Checksum = true;
	return r;
}

bool Mode::isBech32() const {
	return this->scorer == "bech32" || this->scorer == "bech32count";
}
