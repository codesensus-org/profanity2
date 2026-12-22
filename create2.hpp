#ifndef HPP_CREATE2
#define HPP_CREATE2

/* Where a contract deployed with CREATE2 lands, and how the kernels are told to
 * look for it. A single file because the layout below is an agreement between
 * three places — this header, the kernels it is compiled into, and the salt the
 * host puts back together to print — and an agreement kept in three places is
 * one that will eventually be kept in two.
 */

#include <algorithm>

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

/* The address is the last twenty bytes of
 *
 *     keccak256(0xff ++ factory ++ salt ++ keccak256(init_code))
 *
 * which is 1 + 20 + 32 + 32 bytes of preimage, and the byte that ends a keccak
 * message goes after it. Twenty-two words covers all of that; the kernels take
 * it a word at a time, only the salt's last eight bytes changing between one
 * candidate and the next. */
#define PROFANITY_CREATE2_PREIMAGE 85
#define PROFANITY_CREATE2_WORDS 22

/* Where in that preimage those eight bytes sit: past the 0xff, the twenty bytes
 * of the deploying contract, and the salt's first twenty-four. */
#define PROFANITY_CREATE2_COUNTER 45

/* What a CREATE2 search holds fixed. The salt is what it varies, but not all of
 * it: a factory that guards against front-running insists the first twenty
 * bytes be the address deploying through it, so the caller goes there and the
 * search has the rest. Nothing insists on it when the caller is left at zero,
 * which is also what such a factory takes to mean "anyone may deploy this". */
typedef struct {
	cl_uchar factory[20];
	cl_uchar caller[20];
	cl_uchar initCodeHash[32];
	// CREATE3 only — see below. Zero for a CREATE2 search.
	cl_uchar sender[20];
	cl_uchar saltPrefix;
	// CREATE3 only: the salt's last sixteen bytes when they are fixed, which
	// moves the counter to bytes 8 to 15. See PROFANITY_SALT_TAIL.
	cl_uchar saltTail[16];
	cl_uchar tailed;
	// CREATE3 only: how many of the proxy's nonces to score, from 1. Zero is
	// read as one. See PROFANITY_CREATE3_MAX_NONCES.
	cl_uchar nonces;
} create2;

/* The preimage as the words a kernel copies into its hash state. The 0x01 that
 * ends the message is here; the 0x80 that ends the block is the one thing
 * sha3_keccakf puts there itself. Whatever the salt holds at
 * PROFANITY_CREATE2_COUNTER is written over per work item.
 *
 * The words are packed the way a little-endian device reads its hash state back
 * as bytes, which is the same assumption the scoring makes of an address. */
inline void buildCreate2Template(cl_uint * const words, const create2 & fixed, const cl_uchar * const salt) {
	cl_uchar preimage[PROFANITY_CREATE2_WORDS * 4] = { 0 };

	preimage[0] = 0xff;
	std::copy(fixed.factory, fixed.factory + 20, preimage + 1);
	std::copy(salt, salt + 32, preimage + 21);
	std::copy(fixed.initCodeHash, fixed.initCodeHash + 32, preimage + 53);
	preimage[PROFANITY_CREATE2_PREIMAGE] = 0x01;

	for (size_t i = 0; i < PROFANITY_CREATE2_WORDS; ++i) {
		words[i] = (cl_uint) preimage[i * 4]
			| ((cl_uint) preimage[i * 4 + 1] << 8)
			| ((cl_uint) preimage[i * 4 + 2] << 16)
			| ((cl_uint) preimage[i * 4 + 3] << 24);
	}
}

/* Which lane the counter starts in and how far up it. The kernel puts it there
 * with a shift into each of the two lanes it straddles rather than a byte at a
 * time, and needs to be told where from — see profanity_create2. */
#define PROFANITY_CREATE2_COUNTER_LANE (PROFANITY_CREATE2_COUNTER / 8)
#define PROFANITY_CREATE2_COUNTER_SHIFT ((PROFANITY_CREATE2_COUNTER % 8) * 8)

/* A counter starting on a lane boundary would leave that kernel shifting a
 * 64-bit value by 64, which is undefined rather than zero. */
static_assert(PROFANITY_CREATE2_COUNTER_SHIFT != 0, "the counter must straddle two lanes");
static_assert(PROFANITY_CREATE2_COUNTER / 8 + 1 < PROFANITY_CREATE2_WORDS / 2, "the counter must fall inside the words the template covers");

/* profanity_create2 writes its state at indices the compiler can see, which is
 * the whole point of how it is written, so the two lanes the counter lands in
 * are spelled out there rather than worked out. This is the agreement. */
static_assert(PROFANITY_CREATE2_COUNTER_LANE == 5, "profanity_create2 spells out lanes 5 and 6 as the ones the counter falls in");

/* The salt a counter stands for: the one a device is searching from, with the
 * counter written over its last eight bytes exactly as the kernel writes it.
 * Big endian, so that a salt read off a printed line counts upwards the way it
 * is written — which order it is in changes nothing about the search, one salt
 * being as good as another, but the two sides have to agree on it. */
inline void applyCreate2Counter(cl_uchar * const salt, const cl_ulong counter, const size_t at = 24) {
	for (int i = 0; i < 8; ++i) {
		salt[at + i] = (cl_uchar)(counter >> ((7 - i) * 8));
	}
}

/* CREATE3                                                                  */
/*
 * A CREATE3 deployment is two: the factory deploys a fixed proxy with CREATE2,
 * and the proxy deploys the contract with CREATE, as its first and only
 * deployment. So the address is the last twenty bytes of
 *
 *     keccak256(0xd6 ++ 0x94 ++ proxy ++ 0x01)
 *
 * — the RLP of the proxy and a nonce of one, a contract's nonce starting there
 * by EIP-161 — where proxy is the CREATE2 address above, with the proxy's init
 * code in place of the contract's. Nothing about the contract itself goes in,
 * which is the point of it: the same salt lands on the same address whatever is
 * deployed there, on every chain the factory sits at the same address on.
 *
 * Which is also why most factories do not take the salt as it is given. Anyone
 * watching the mempool could take it and deploy something else entirely at the
 * address it was mined for, so they hash it with the address calling them
 * first, and it is that hash which goes into the CREATE2:
 *
 *   none    the salt as given — Solady's or solmate's CREATE3 called directly
 *   packed  keccak256(abi.encodePacked(sender, salt)), 52 bytes — ZeframLou's
 *           CREATE3Factory
 *   abi     keccak256(abi.encode(sender, salt)), 64 bytes — CreateX, when the
 *           salt starts with the sender and a zero byte, and Axelar's deployer
 *
 * saltPrefix is how many bytes come before the salt in that hash: 0, 20 or 32.
 */

/* keccak256(0x67363d3d37363d34f03d5260086018f3), the proxy Solady, solmate and
 * CreateX all deploy: the default for --init-code-hash under --create3. */
#define PROFANITY_CREATE3_PROXY_HASH "21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f"

/* The salt's hash takes up to thirty-two bytes of prefix, thirty-two of salt and
 * the byte that ends the message: nine lanes. */
#define PROFANITY_CREATE3_SALT_WORDS 18

/* Where the counter sits in that preimage: the salt's last eight bytes, after
 * however much prefix there is. A 32-byte prefix puts it exactly in lane seven
 * and a 20-byte one across lanes five and six, so the kernel is told the lane
 * and the shift as it is for CREATE2, and does without the mask at a shift of
 * zero. */
inline size_t create3SaltCounter(const cl_uchar saltPrefix, const size_t counterAt = 24) {
	return saltPrefix + counterAt;
}

/* A salt whose last sixteen bytes are not the searcher's to choose. 1inch's
 * Address NFT mints from a sixteen-byte "magic" and fills the rest of the salt
 * with the low half of keccak256(account) itself, so a search for it varies the
 * first half and keeps the second: the counter in bytes 8 to 15, the device
 * nonce in 4 to 7, and the first four zero. Where the counter starts in the
 * salt, either way: */
#define PROFANITY_SALT_TAIL 16

/* A factory that lets the deployer pick which of its proxy's nonces deploys
 * the contract — Many Zeros mints with a uint8 `nonce` and deploys at proxy
 * nonce `nonce + 1` — makes every proxy worth that many addresses, each one
 * CREATE hash away from it. So the CREATE2 hash behind a proxy is paid once
 * and shared out over all of them. Up to 127: every nonce from 1 to 0x7f is
 * one byte of RLP, which keeps the CREATE preimage to the three lanes
 * sha3_keccakf_contract is specialised for, and by 127 the CREATE2 hash is
 * already under a percent of what an address costs. */
#define PROFANITY_CREATE3_MAX_NONCES 127
inline size_t create3Nonces(const create2 & fixed) {
	return fixed.nonces == 0 ? 1 : fixed.nonces;
}
inline size_t saltCounterAt(const create2 & fixed) {
	return fixed.tailed ? 8 : 24;
}

/* The salt's hash as the words a kernel copies into its hash state, packed as
 * buildCreate2Template packs its own. Only read when saltPrefix is not zero. */
inline void buildCreate3SaltTemplate(cl_uint * const words, const create2 & fixed, const cl_uchar * const salt) {
	cl_uchar preimage[PROFANITY_CREATE3_SALT_WORDS * 4] = { 0 };

	// abi.encode pads an address on the left to a full word.
	const size_t senderAt = fixed.saltPrefix == 32 ? 12 : 0;
	if (fixed.saltPrefix != 0) {
		std::copy(fixed.sender, fixed.sender + 20, preimage + senderAt);
	}
	std::copy(salt, salt + 32, preimage + fixed.saltPrefix);
	preimage[fixed.saltPrefix + 32] = 0x01;

	for (size_t i = 0; i < PROFANITY_CREATE3_SALT_WORDS; ++i) {
		words[i] = (cl_uint) preimage[i * 4]
			| ((cl_uint) preimage[i * 4 + 1] << 8)
			| ((cl_uint) preimage[i * 4 + 2] << 16)
			| ((cl_uint) preimage[i * 4 + 3] << 24);
	}
}

/* The device nonce goes in the salt's bytes 21 to 23 for CREATE3 rather than 20
 * to 23: CreateX reads byte 20 of a salt that starts with the sender as a flag,
 * zero for the same address on every chain, one for this chain only and
 * anything else a revert. Zero is what CREATE3 is for. */
#define PROFANITY_CREATE3_NONCE 21

#endif /* HPP_CREATE2 */
