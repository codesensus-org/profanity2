/* bitcoin.cl
 * ==========
 * What a key search needs to look for a Bitcoin native SegWit address in place
 * of an Ethereum one: the hash that turns a public key into an address, and the
 * bech32 alphabet it is written out in.
 *
 * A pay-to-witness-public-key-hash address is
 *
 *     bech32("bc", 0, RIPEMD160(SHA256(compressed public key)))
 *
 * and the twenty bytes in the middle are what the rest of profanity.cl calls an
 * address: the scoring, the result buffer and the host's printing all take
 * twenty bytes, and none of them cares what hash produced them. So the point
 * arithmetic and its six automorphisms are untouched by this file. Negating a
 * point flips the parity byte its compressed form starts with, and the
 * endomorphism changes its x, so all six still hash to different addresses,
 * and the private key behind each is derived exactly as for Ethereum.
 *
 * What does change is how an address is read. bech32 writes five bits a
 * character, so the twenty bytes are thirty-two characters, and a checksum of
 * six more follows them. Everything after "bc1q" is the thirty-eight characters
 * the scorers here grade; the "q" is the witness version, zero, and the same
 * on every address a search can find.
 *
 * Compiled ahead of profanity.cl, which hashes a point with bitcoin_hash160
 * in place of keccak when the host defines PROFANITY_BITCOIN. Nothing here
 * reads anything profanity.cl defines, which is what lets it go first.
 */

// The i'th of the twenty bytes in the five words an address is held in, the
// same order profanity_byte in profanity.cl reads them in.
#define BITCOIN_BYTE(address, i) ((uchar)((address)[(i) >> 2] >> (((i) & 3) << 3)))
#define BITCOIN_BSWAP32(n) (rotate((n) & 0x00FF00FFU, 24U) | (rotate((n), 8U) & 0x00FF00FFU))

/* ------------------------------------------------------------------------ */
/* SHA-256                                                                   */
/* ------------------------------------------------------------------------ */
// Written as one block over sixteen words the caller lays out, unrolled in
// full: the message is a compressed public key, thirty-three bytes, so seven of
// the sixteen words are constants and the compiler folds whatever they feed.

#define SHA256_ROTR(x, n) rotate((uint)(x), (uint)(32 - (n)))
#define SHA256_CH(x, y, z) bitselect((z), (y), (x))
#define SHA256_MAJ(x, y, z) bitselect((x), (y), (z) ^ (x))
#define SHA256_S0(x) (SHA256_ROTR(x, 2) ^ SHA256_ROTR(x, 13) ^ SHA256_ROTR(x, 22))
#define SHA256_S1(x) (SHA256_ROTR(x, 6) ^ SHA256_ROTR(x, 11) ^ SHA256_ROTR(x, 25))
#define SHA256_s0(x) (SHA256_ROTR(x, 7) ^ SHA256_ROTR(x, 18) ^ ((x) >> 3))
#define SHA256_s1(x) (SHA256_ROTR(x, 17) ^ SHA256_ROTR(x, 19) ^ ((x) >> 10))

__constant const uint sha256_k[64] = {
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

// One compression from the initial hash value: w is the block, big endian, and
// is overwritten with the message schedule; h receives the digest, eight words
// big endian.
static inline void sha256_block(uint * const w, uint * const h) {
	uint a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
	uint e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, k = 0x5be0cd19;

	#pragma unroll
	for (int i = 0; i < 64; ++i) {
		if (i >= 16) {
			w[i & 15] += SHA256_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] + SHA256_s0(w[(i - 15) & 15]);
		}

		const uint t1 = k + SHA256_S1(e) + SHA256_CH(e, f, g) + sha256_k[i] + w[i & 15];
		const uint t2 = SHA256_S0(a) + SHA256_MAJ(a, b, c);

		k = g; g = f; f = e; e = d + t1;
		d = c; c = b; b = a; a = t1 + t2;
	}

	h[0] = 0x6a09e667 + a; h[1] = 0xbb67ae85 + b; h[2] = 0x3c6ef372 + c; h[3] = 0xa54ff53a + d;
	h[4] = 0x510e527f + e; h[5] = 0x9b05688c + f; h[6] = 0x1f83d9ab + g; h[7] = 0x5be0cd19 + k;
}

/* ------------------------------------------------------------------------ */
/* RIPEMD-160                                                                */
/* ------------------------------------------------------------------------ */
// Two lines of eighty steps each over the same block. The message words are
// read little endian, which is the opposite of SHA-256, and so is the digest:
// its five words, stored as they are, are the twenty bytes in order on a device
// that is itself little endian, which is the layout profanity_byte reads.

#define RMD_F1(x, y, z) ((x) ^ (y) ^ (z))
#define RMD_F2(x, y, z) bitselect((z), (y), (x))
#define RMD_F3(x, y, z) (((x) | ~(y)) ^ (z))
#define RMD_F4(x, y, z) bitselect((y), (x), (z))
#define RMD_F5(x, y, z) ((x) ^ ((y) | ~(z)))

#define RMD_STEP(F, a, b, c, d, e, x, k, s) \
	{ \
		a += F(b, c, d) + (x) + (k); \
		a = rotate(a, (uint)(s)) + e; \
		c = rotate(c, 10U); \
	}

static inline void ripemd160_block(const uint * const x, uint * const h) {
	uint al = 0x67452301, bl = 0xefcdab89, cl = 0x98badcfe, dl = 0x10325476, el = 0xc3d2e1f0;
	uint ar = al, br = bl, cr = cl, dr = dl, er = el;

	// Left line.
	RMD_STEP(RMD_F1, al, bl, cl, dl, el, x[ 0], 0x00000000, 11);
	RMD_STEP(RMD_F1, el, al, bl, cl, dl, x[ 1], 0x00000000, 14);
	RMD_STEP(RMD_F1, dl, el, al, bl, cl, x[ 2], 0x00000000, 15);
	RMD_STEP(RMD_F1, cl, dl, el, al, bl, x[ 3], 0x00000000, 12);
	RMD_STEP(RMD_F1, bl, cl, dl, el, al, x[ 4], 0x00000000,  5);
	RMD_STEP(RMD_F1, al, bl, cl, dl, el, x[ 5], 0x00000000,  8);
	RMD_STEP(RMD_F1, el, al, bl, cl, dl, x[ 6], 0x00000000,  7);
	RMD_STEP(RMD_F1, dl, el, al, bl, cl, x[ 7], 0x00000000,  9);
	RMD_STEP(RMD_F1, cl, dl, el, al, bl, x[ 8], 0x00000000, 11);
	RMD_STEP(RMD_F1, bl, cl, dl, el, al, x[ 9], 0x00000000, 13);
	RMD_STEP(RMD_F1, al, bl, cl, dl, el, x[10], 0x00000000, 14);
	RMD_STEP(RMD_F1, el, al, bl, cl, dl, x[11], 0x00000000, 15);
	RMD_STEP(RMD_F1, dl, el, al, bl, cl, x[12], 0x00000000,  6);
	RMD_STEP(RMD_F1, cl, dl, el, al, bl, x[13], 0x00000000,  7);
	RMD_STEP(RMD_F1, bl, cl, dl, el, al, x[14], 0x00000000,  9);
	RMD_STEP(RMD_F1, al, bl, cl, dl, el, x[15], 0x00000000,  8);

	RMD_STEP(RMD_F2, el, al, bl, cl, dl, x[ 7], 0x5a827999,  7);
	RMD_STEP(RMD_F2, dl, el, al, bl, cl, x[ 4], 0x5a827999,  6);
	RMD_STEP(RMD_F2, cl, dl, el, al, bl, x[13], 0x5a827999,  8);
	RMD_STEP(RMD_F2, bl, cl, dl, el, al, x[ 1], 0x5a827999, 13);
	RMD_STEP(RMD_F2, al, bl, cl, dl, el, x[10], 0x5a827999, 11);
	RMD_STEP(RMD_F2, el, al, bl, cl, dl, x[ 6], 0x5a827999,  9);
	RMD_STEP(RMD_F2, dl, el, al, bl, cl, x[15], 0x5a827999,  7);
	RMD_STEP(RMD_F2, cl, dl, el, al, bl, x[ 3], 0x5a827999, 15);
	RMD_STEP(RMD_F2, bl, cl, dl, el, al, x[12], 0x5a827999,  7);
	RMD_STEP(RMD_F2, al, bl, cl, dl, el, x[ 0], 0x5a827999, 12);
	RMD_STEP(RMD_F2, el, al, bl, cl, dl, x[ 9], 0x5a827999, 15);
	RMD_STEP(RMD_F2, dl, el, al, bl, cl, x[ 5], 0x5a827999,  9);
	RMD_STEP(RMD_F2, cl, dl, el, al, bl, x[ 2], 0x5a827999, 11);
	RMD_STEP(RMD_F2, bl, cl, dl, el, al, x[14], 0x5a827999,  7);
	RMD_STEP(RMD_F2, al, bl, cl, dl, el, x[11], 0x5a827999, 13);
	RMD_STEP(RMD_F2, el, al, bl, cl, dl, x[ 8], 0x5a827999, 12);

	RMD_STEP(RMD_F3, dl, el, al, bl, cl, x[ 3], 0x6ed9eba1, 11);
	RMD_STEP(RMD_F3, cl, dl, el, al, bl, x[10], 0x6ed9eba1, 13);
	RMD_STEP(RMD_F3, bl, cl, dl, el, al, x[14], 0x6ed9eba1,  6);
	RMD_STEP(RMD_F3, al, bl, cl, dl, el, x[ 4], 0x6ed9eba1,  7);
	RMD_STEP(RMD_F3, el, al, bl, cl, dl, x[ 9], 0x6ed9eba1, 14);
	RMD_STEP(RMD_F3, dl, el, al, bl, cl, x[15], 0x6ed9eba1,  9);
	RMD_STEP(RMD_F3, cl, dl, el, al, bl, x[ 8], 0x6ed9eba1, 13);
	RMD_STEP(RMD_F3, bl, cl, dl, el, al, x[ 1], 0x6ed9eba1, 15);
	RMD_STEP(RMD_F3, al, bl, cl, dl, el, x[ 2], 0x6ed9eba1, 14);
	RMD_STEP(RMD_F3, el, al, bl, cl, dl, x[ 7], 0x6ed9eba1,  8);
	RMD_STEP(RMD_F3, dl, el, al, bl, cl, x[ 0], 0x6ed9eba1, 13);
	RMD_STEP(RMD_F3, cl, dl, el, al, bl, x[ 6], 0x6ed9eba1,  6);
	RMD_STEP(RMD_F3, bl, cl, dl, el, al, x[13], 0x6ed9eba1,  5);
	RMD_STEP(RMD_F3, al, bl, cl, dl, el, x[11], 0x6ed9eba1, 12);
	RMD_STEP(RMD_F3, el, al, bl, cl, dl, x[ 5], 0x6ed9eba1,  7);
	RMD_STEP(RMD_F3, dl, el, al, bl, cl, x[12], 0x6ed9eba1,  5);

	RMD_STEP(RMD_F4, cl, dl, el, al, bl, x[ 1], 0x8f1bbcdc, 11);
	RMD_STEP(RMD_F4, bl, cl, dl, el, al, x[ 9], 0x8f1bbcdc, 12);
	RMD_STEP(RMD_F4, al, bl, cl, dl, el, x[11], 0x8f1bbcdc, 14);
	RMD_STEP(RMD_F4, el, al, bl, cl, dl, x[10], 0x8f1bbcdc, 15);
	RMD_STEP(RMD_F4, dl, el, al, bl, cl, x[ 0], 0x8f1bbcdc, 14);
	RMD_STEP(RMD_F4, cl, dl, el, al, bl, x[ 8], 0x8f1bbcdc, 15);
	RMD_STEP(RMD_F4, bl, cl, dl, el, al, x[12], 0x8f1bbcdc,  9);
	RMD_STEP(RMD_F4, al, bl, cl, dl, el, x[ 4], 0x8f1bbcdc,  8);
	RMD_STEP(RMD_F4, el, al, bl, cl, dl, x[13], 0x8f1bbcdc,  9);
	RMD_STEP(RMD_F4, dl, el, al, bl, cl, x[ 3], 0x8f1bbcdc, 14);
	RMD_STEP(RMD_F4, cl, dl, el, al, bl, x[ 7], 0x8f1bbcdc,  5);
	RMD_STEP(RMD_F4, bl, cl, dl, el, al, x[15], 0x8f1bbcdc,  6);
	RMD_STEP(RMD_F4, al, bl, cl, dl, el, x[14], 0x8f1bbcdc,  8);
	RMD_STEP(RMD_F4, el, al, bl, cl, dl, x[ 5], 0x8f1bbcdc,  6);
	RMD_STEP(RMD_F4, dl, el, al, bl, cl, x[ 6], 0x8f1bbcdc,  5);
	RMD_STEP(RMD_F4, cl, dl, el, al, bl, x[ 2], 0x8f1bbcdc, 12);

	RMD_STEP(RMD_F5, bl, cl, dl, el, al, x[ 4], 0xa953fd4e,  9);
	RMD_STEP(RMD_F5, al, bl, cl, dl, el, x[ 0], 0xa953fd4e, 15);
	RMD_STEP(RMD_F5, el, al, bl, cl, dl, x[ 5], 0xa953fd4e,  5);
	RMD_STEP(RMD_F5, dl, el, al, bl, cl, x[ 9], 0xa953fd4e, 11);
	RMD_STEP(RMD_F5, cl, dl, el, al, bl, x[ 7], 0xa953fd4e,  6);
	RMD_STEP(RMD_F5, bl, cl, dl, el, al, x[12], 0xa953fd4e,  8);
	RMD_STEP(RMD_F5, al, bl, cl, dl, el, x[ 2], 0xa953fd4e, 13);
	RMD_STEP(RMD_F5, el, al, bl, cl, dl, x[10], 0xa953fd4e, 12);
	RMD_STEP(RMD_F5, dl, el, al, bl, cl, x[14], 0xa953fd4e,  5);
	RMD_STEP(RMD_F5, cl, dl, el, al, bl, x[ 1], 0xa953fd4e, 12);
	RMD_STEP(RMD_F5, bl, cl, dl, el, al, x[ 3], 0xa953fd4e, 13);
	RMD_STEP(RMD_F5, al, bl, cl, dl, el, x[ 8], 0xa953fd4e, 14);
	RMD_STEP(RMD_F5, el, al, bl, cl, dl, x[11], 0xa953fd4e, 11);
	RMD_STEP(RMD_F5, dl, el, al, bl, cl, x[ 6], 0xa953fd4e,  8);
	RMD_STEP(RMD_F5, cl, dl, el, al, bl, x[15], 0xa953fd4e,  5);
	RMD_STEP(RMD_F5, bl, cl, dl, el, al, x[13], 0xa953fd4e,  6);

	// Right line.
	RMD_STEP(RMD_F5, ar, br, cr, dr, er, x[ 5], 0x50a28be6,  8);
	RMD_STEP(RMD_F5, er, ar, br, cr, dr, x[14], 0x50a28be6,  9);
	RMD_STEP(RMD_F5, dr, er, ar, br, cr, x[ 7], 0x50a28be6,  9);
	RMD_STEP(RMD_F5, cr, dr, er, ar, br, x[ 0], 0x50a28be6, 11);
	RMD_STEP(RMD_F5, br, cr, dr, er, ar, x[ 9], 0x50a28be6, 13);
	RMD_STEP(RMD_F5, ar, br, cr, dr, er, x[ 2], 0x50a28be6, 15);
	RMD_STEP(RMD_F5, er, ar, br, cr, dr, x[11], 0x50a28be6, 15);
	RMD_STEP(RMD_F5, dr, er, ar, br, cr, x[ 4], 0x50a28be6,  5);
	RMD_STEP(RMD_F5, cr, dr, er, ar, br, x[13], 0x50a28be6,  7);
	RMD_STEP(RMD_F5, br, cr, dr, er, ar, x[ 6], 0x50a28be6,  7);
	RMD_STEP(RMD_F5, ar, br, cr, dr, er, x[15], 0x50a28be6,  8);
	RMD_STEP(RMD_F5, er, ar, br, cr, dr, x[ 8], 0x50a28be6, 11);
	RMD_STEP(RMD_F5, dr, er, ar, br, cr, x[ 1], 0x50a28be6, 14);
	RMD_STEP(RMD_F5, cr, dr, er, ar, br, x[10], 0x50a28be6, 14);
	RMD_STEP(RMD_F5, br, cr, dr, er, ar, x[ 3], 0x50a28be6, 12);
	RMD_STEP(RMD_F5, ar, br, cr, dr, er, x[12], 0x50a28be6,  6);

	RMD_STEP(RMD_F4, er, ar, br, cr, dr, x[ 6], 0x5c4dd124,  9);
	RMD_STEP(RMD_F4, dr, er, ar, br, cr, x[11], 0x5c4dd124, 13);
	RMD_STEP(RMD_F4, cr, dr, er, ar, br, x[ 3], 0x5c4dd124, 15);
	RMD_STEP(RMD_F4, br, cr, dr, er, ar, x[ 7], 0x5c4dd124,  7);
	RMD_STEP(RMD_F4, ar, br, cr, dr, er, x[ 0], 0x5c4dd124, 12);
	RMD_STEP(RMD_F4, er, ar, br, cr, dr, x[13], 0x5c4dd124,  8);
	RMD_STEP(RMD_F4, dr, er, ar, br, cr, x[ 5], 0x5c4dd124,  9);
	RMD_STEP(RMD_F4, cr, dr, er, ar, br, x[10], 0x5c4dd124, 11);
	RMD_STEP(RMD_F4, br, cr, dr, er, ar, x[14], 0x5c4dd124,  7);
	RMD_STEP(RMD_F4, ar, br, cr, dr, er, x[15], 0x5c4dd124,  7);
	RMD_STEP(RMD_F4, er, ar, br, cr, dr, x[ 8], 0x5c4dd124, 12);
	RMD_STEP(RMD_F4, dr, er, ar, br, cr, x[12], 0x5c4dd124,  7);
	RMD_STEP(RMD_F4, cr, dr, er, ar, br, x[ 4], 0x5c4dd124,  6);
	RMD_STEP(RMD_F4, br, cr, dr, er, ar, x[ 9], 0x5c4dd124, 15);
	RMD_STEP(RMD_F4, ar, br, cr, dr, er, x[ 1], 0x5c4dd124, 13);
	RMD_STEP(RMD_F4, er, ar, br, cr, dr, x[ 2], 0x5c4dd124, 11);

	RMD_STEP(RMD_F3, dr, er, ar, br, cr, x[15], 0x6d703ef3,  9);
	RMD_STEP(RMD_F3, cr, dr, er, ar, br, x[ 5], 0x6d703ef3,  7);
	RMD_STEP(RMD_F3, br, cr, dr, er, ar, x[ 1], 0x6d703ef3, 15);
	RMD_STEP(RMD_F3, ar, br, cr, dr, er, x[ 3], 0x6d703ef3, 11);
	RMD_STEP(RMD_F3, er, ar, br, cr, dr, x[ 7], 0x6d703ef3,  8);
	RMD_STEP(RMD_F3, dr, er, ar, br, cr, x[14], 0x6d703ef3,  6);
	RMD_STEP(RMD_F3, cr, dr, er, ar, br, x[ 6], 0x6d703ef3,  6);
	RMD_STEP(RMD_F3, br, cr, dr, er, ar, x[ 9], 0x6d703ef3, 14);
	RMD_STEP(RMD_F3, ar, br, cr, dr, er, x[11], 0x6d703ef3, 12);
	RMD_STEP(RMD_F3, er, ar, br, cr, dr, x[ 8], 0x6d703ef3, 13);
	RMD_STEP(RMD_F3, dr, er, ar, br, cr, x[12], 0x6d703ef3,  5);
	RMD_STEP(RMD_F3, cr, dr, er, ar, br, x[ 2], 0x6d703ef3, 14);
	RMD_STEP(RMD_F3, br, cr, dr, er, ar, x[10], 0x6d703ef3, 13);
	RMD_STEP(RMD_F3, ar, br, cr, dr, er, x[ 0], 0x6d703ef3, 13);
	RMD_STEP(RMD_F3, er, ar, br, cr, dr, x[ 4], 0x6d703ef3,  7);
	RMD_STEP(RMD_F3, dr, er, ar, br, cr, x[13], 0x6d703ef3,  5);

	RMD_STEP(RMD_F2, cr, dr, er, ar, br, x[ 8], 0x7a6d76e9, 15);
	RMD_STEP(RMD_F2, br, cr, dr, er, ar, x[ 6], 0x7a6d76e9,  5);
	RMD_STEP(RMD_F2, ar, br, cr, dr, er, x[ 4], 0x7a6d76e9,  8);
	RMD_STEP(RMD_F2, er, ar, br, cr, dr, x[ 1], 0x7a6d76e9, 11);
	RMD_STEP(RMD_F2, dr, er, ar, br, cr, x[ 3], 0x7a6d76e9, 14);
	RMD_STEP(RMD_F2, cr, dr, er, ar, br, x[11], 0x7a6d76e9, 14);
	RMD_STEP(RMD_F2, br, cr, dr, er, ar, x[15], 0x7a6d76e9,  6);
	RMD_STEP(RMD_F2, ar, br, cr, dr, er, x[ 0], 0x7a6d76e9, 14);
	RMD_STEP(RMD_F2, er, ar, br, cr, dr, x[ 5], 0x7a6d76e9,  6);
	RMD_STEP(RMD_F2, dr, er, ar, br, cr, x[12], 0x7a6d76e9,  9);
	RMD_STEP(RMD_F2, cr, dr, er, ar, br, x[ 2], 0x7a6d76e9, 12);
	RMD_STEP(RMD_F2, br, cr, dr, er, ar, x[13], 0x7a6d76e9,  9);
	RMD_STEP(RMD_F2, ar, br, cr, dr, er, x[ 9], 0x7a6d76e9, 12);
	RMD_STEP(RMD_F2, er, ar, br, cr, dr, x[ 7], 0x7a6d76e9,  5);
	RMD_STEP(RMD_F2, dr, er, ar, br, cr, x[10], 0x7a6d76e9, 15);
	RMD_STEP(RMD_F2, cr, dr, er, ar, br, x[14], 0x7a6d76e9,  8);

	RMD_STEP(RMD_F1, br, cr, dr, er, ar, x[12], 0x00000000,  8);
	RMD_STEP(RMD_F1, ar, br, cr, dr, er, x[15], 0x00000000,  5);
	RMD_STEP(RMD_F1, er, ar, br, cr, dr, x[10], 0x00000000, 12);
	RMD_STEP(RMD_F1, dr, er, ar, br, cr, x[ 4], 0x00000000,  9);
	RMD_STEP(RMD_F1, cr, dr, er, ar, br, x[ 1], 0x00000000, 12);
	RMD_STEP(RMD_F1, br, cr, dr, er, ar, x[ 5], 0x00000000,  5);
	RMD_STEP(RMD_F1, ar, br, cr, dr, er, x[ 8], 0x00000000, 14);
	RMD_STEP(RMD_F1, er, ar, br, cr, dr, x[ 7], 0x00000000,  6);
	RMD_STEP(RMD_F1, dr, er, ar, br, cr, x[ 6], 0x00000000,  8);
	RMD_STEP(RMD_F1, cr, dr, er, ar, br, x[ 2], 0x00000000, 13);
	RMD_STEP(RMD_F1, br, cr, dr, er, ar, x[13], 0x00000000,  6);
	RMD_STEP(RMD_F1, ar, br, cr, dr, er, x[14], 0x00000000,  5);
	RMD_STEP(RMD_F1, er, ar, br, cr, dr, x[ 0], 0x00000000, 15);
	RMD_STEP(RMD_F1, dr, er, ar, br, cr, x[ 3], 0x00000000, 13);
	RMD_STEP(RMD_F1, cr, dr, er, ar, br, x[ 9], 0x00000000, 11);
	RMD_STEP(RMD_F1, br, cr, dr, er, ar, x[11], 0x00000000, 11);

	const uint t = 0xefcdab89 + cl + dr;
	h[1] = 0x98badcfe + dl + er;
	h[2] = 0x10325476 + el + ar;
	h[3] = 0xc3d2e1f0 + al + br;
	h[4] = 0x67452301 + bl + cr;
	h[0] = t;
}

/* ------------------------------------------------------------------------ */
/* HASH160 of a public key                                                   */
/* ------------------------------------------------------------------------ */
// RIPEMD160(SHA256(0x02 | 0x03 for the parity of y, then x big endian)), into
// the five words profanity.cl holds an address in. x comes as an mp_number's
// eight little-endian words, so its most significant word is x[7].
//
// SHA-256 sees thirty-three bytes and its padding: the parity byte, x, then
// 0x80 and a length of 264 bits. Everything after the ninth word is zero but
// that length, and the compiler is left to fold it.
static inline void bitcoin_hash160(const uint * const x, const uint yOdd, uint * const address) {
	uint w[16];

	w[0] = ((0x02 | yOdd) << 24) | (x[7] >> 8);
	w[1] = (x[7] << 24) | (x[6] >> 8);
	w[2] = (x[6] << 24) | (x[5] >> 8);
	w[3] = (x[5] << 24) | (x[4] >> 8);
	w[4] = (x[4] << 24) | (x[3] >> 8);
	w[5] = (x[3] << 24) | (x[2] >> 8);
	w[6] = (x[2] << 24) | (x[1] >> 8);
	w[7] = (x[1] << 24) | (x[0] >> 8);
	w[8] = (x[0] << 24) | 0x00800000;
	w[9] = 0; w[10] = 0; w[11] = 0; w[12] = 0; w[13] = 0; w[14] = 0;
	w[15] = 33 * 8;

	uint digest[8];
	sha256_block(w, digest);

	// RIPEMD-160 over the thirty-two byte digest, which it reads little endian,
	// then 0x80 and a length of 256 bits.
	uint m[16];
	m[0] = BITCOIN_BSWAP32(digest[0]);
	m[1] = BITCOIN_BSWAP32(digest[1]);
	m[2] = BITCOIN_BSWAP32(digest[2]);
	m[3] = BITCOIN_BSWAP32(digest[3]);
	m[4] = BITCOIN_BSWAP32(digest[4]);
	m[5] = BITCOIN_BSWAP32(digest[5]);
	m[6] = BITCOIN_BSWAP32(digest[6]);
	m[7] = BITCOIN_BSWAP32(digest[7]);
	m[8] = 0x80;
	m[9] = 0; m[10] = 0; m[11] = 0; m[12] = 0; m[13] = 0;
	m[14] = 32 * 8;
	m[15] = 0;

	ripemd160_block(m, address);
}

/* ------------------------------------------------------------------------ */
/* bech32                                                                    */
/* ------------------------------------------------------------------------ */
// The thirty-eight characters after "bc1q", laid out the way the scorers below
// read them: five ulongs of eight five-bit characters each, forty bits with the
// first character of a chunk in its top field. Character i is field i % 8 of
// chunk i / 8, whose lowest bit is bit 35 - 5 * (i % 8). The first four chunks are the twenty bytes, five
// each; the fifth holds the checksum's six characters and two fields of padding
// that never score.
//
// The checksum is BIP-173's polymod over the human-readable part, the witness
// version, the data and six zeros, with the result exclusive-or'd with one.
// Everything before the data is the same on every address, so it is folded into
// the state the loop starts from — 0x3d5a5fd2 is what "bc" and version zero
// leave behind. Forty-odd shifts and exclusive-ors a character, which is real
// money next to a hash, so a search whose pattern can never reach the checksum
// is built with PROFANITY_BECH32_CHECKSUM at zero and skips it: Mode::bech32
// works out which searches those are.

#ifndef PROFANITY_BECH32_CHECKSUM
#define PROFANITY_BECH32_CHECKSUM 1
#endif

#define PROFANITY_BECH32_CHARS 38
#define PROFANITY_BECH32_DATA_CHARS 32

// The field each chunk's characters start at: one bit in five, eight of them.
#define PROFANITY_BECH32_LOW_BITS 0x842108421UL

static inline uint bech32_polymod_step(uint c, const uint v) {
	const uint b = c >> 25;
	c = ((c & 0x1ffffff) << 5) ^ v;
	c ^= (0u - (b & 1)) & 0x3b6a57b2;
	c ^= (0u - ((b >> 1) & 1)) & 0x26508e6d;
	c ^= (0u - ((b >> 2) & 1)) & 0x1ea119fa;
	c ^= (0u - ((b >> 3) & 1)) & 0x3d4233dd;
	c ^= (0u - ((b >> 4) & 1)) & 0x2a1462b3;
	return c;
}

static inline void profanity_bech32_chunks(const uint * const address, ulong * const chunks) {
	#pragma unroll
	for (int i = 0; i < 4; ++i) {
		// Bytes 5i through 5i + 4 as one forty-bit number, the first of them on
		// top: what bech32 cuts into characters from the top down.
		const int at = i * 5;
		chunks[i] = ((ulong)BITCOIN_BYTE(address, at) << 32)
			| ((ulong)BITCOIN_BYTE(address, at + 1) << 24)
			| ((ulong)BITCOIN_BYTE(address, at + 2) << 16)
			| ((ulong)BITCOIN_BYTE(address, at + 3) << 8)
			| (ulong)BITCOIN_BYTE(address, at + 4);
	}

#if PROFANITY_BECH32_CHECKSUM
	uint c = 0x3d5a5fd2;

	#pragma unroll
	for (int i = 0; i < 4; ++i) {
		#pragma unroll
		for (int j = 0; j < 8; ++j) {
			c = bech32_polymod_step(c, (uint)(chunks[i] >> (35 - 5 * j)) & 31);
		}
	}

	#pragma unroll
	for (int j = 0; j < 6; ++j) {
		c = bech32_polymod_step(c, 0);
	}

	c ^= 1;

	// Thirty bits, six characters, the first on top: a chunk is forty bits
	// with its first character in bits 39 to 35, so shifted up by ten they
	// fill the top six fields the way the data fills the others.
	chunks[4] = (ulong)c << 10;
#else
	chunks[4] = 0;
#endif
}

static inline uint bech32_char(const ulong * const chunks, const int i) {
	return (uint)(chunks[i >> 3] >> (35 - 5 * (i & 7))) & 31;
}

// A one in the low bit of each field of the chunk that holds `wanted`, for all
// eight at once: exclusive-or leaves zero where it matched, and the shifts fold
// each field down to whether anything was left. A field only ever takes bits
// from above it, which are its own, so no field reads its neighbour.
static inline ulong bech32_equal_fields(const ulong chunk, const ulong wanted) {
	const ulong x = chunk ^ wanted;
	const ulong folded = x | (x >> 1) | (x >> 2) | (x >> 3) | (x >> 4);
	return ~folded & PROFANITY_BECH32_LOW_BITS;
}

// The fields of each chunk that hold a real character: all eight in the data,
// the top six in the checksum chunk, and none of it when there is no checksum.
static inline ulong bech32_valid_fields(const int chunk) {
	if (chunk < 4) {
		return PROFANITY_BECH32_LOW_BITS;
	}

	return PROFANITY_BECH32_CHECKSUM ? (PROFANITY_BECH32_LOW_BITS & ~0x21UL) : 0;
}

// --bech32: the same scheme as --matching over thirty-eight five-bit characters
// in place of forty hex ones. Mode::bech32 hands over the pinned characters —
// data1 where each sits in the mask, data2 what it is, as values 0 to 31 — with
// the count of them and the mask's length in the last entry of each. A mask of
// all thirty-eight is anchored where it is written; a shorter one floats, and
// scores at whichever offset its pinned characters match furthest in one run
// from the start.
static inline int profanity_score_fn_bech32(const uint * const address, __constant const uchar * const data1, __constant const uchar * const data2) {
	const int pinned = data1[PROFANITY_MODE_DATA - 1];
	const int length = data2[PROFANITY_MODE_DATA - 1];

	if (pinned == 0) {
		return 0;
	}

	ulong chunks[5];
	profanity_bech32_chunks(address, chunks);

	if (length == PROFANITY_BECH32_CHARS) {
		int run = 0;
		while (run < pinned && bech32_char(chunks, data1[run]) == data2[run]) {
			++run;
		}

		return run;
	}

	// As in profanity_score_fn_matching, look for where the mask's first pinned
	// character actually occurs and only try the offsets that puts it at, rather
	// than every one of them.
	const int firstAt = data1[0];
	const ulong firstIs = (ulong)data2[0] * PROFANITY_BECH32_LOW_BITS;
	const int lastAt = PROFANITY_BECH32_CHARS - length;

	int score = 0;

	for (int i = 0; i < 5; ++i) {
		ulong found = bech32_equal_fields(chunks[i], firstIs) & bech32_valid_fields(i);

		while (found) {
			const ulong lowest = found & (~found + 1UL);
			found ^= lowest;

			// The field's bit is 35 - 5j for the j'th character of the chunk.
			const int bit = (int)popcount(lowest - 1UL);
			const int character = (i << 3) + 7 - bit / 5;
			const int at = character - firstAt;

			if (at < 0 || at > lastAt) {
				continue;
			}

			int run = 1;
			while (run < pinned && bech32_char(chunks, at + data1[run]) == data2[run]) {
				++run;
			}

			score = max(score, run);
		}
	}

	return score;
}

// --bech32-count: how many of the thirty-eight characters are the one in
// data1[0], asked of eight at a time.
static inline int profanity_score_fn_bech32count(const uint * const address, __constant const uchar * const data1, __constant const uchar * const data2) {
	ulong chunks[5];
	profanity_bech32_chunks(address, chunks);

	const ulong wanted = (ulong)data1[0] * PROFANITY_BECH32_LOW_BITS;

	int score = 0;
	for (int i = 0; i < 5; ++i) {
		score += (int)popcount(bech32_equal_fields(chunks[i], wanted) & bech32_valid_fields(i));
	}

	return score;
}
