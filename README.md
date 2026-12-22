# profanity2

The absolute fastest GPU vanity address generator for Ethereum. Describe the address you want and it searches billions of candidates per second until one matches.

Tell your friends it's to optimize gas with zero bytes, but really it's to flex on the [Vanity leaderboard](https://dune.com/aurelien/vanity).

![Screenshot](/img/screenshot.png?raw=true "Wow! That's a lot of zeros!")

This repository is a performance-focused fork of [1inch/profanity2](https://github.com/1inch/profanity2), which is itself the safe rework of the original `profanity`.\
Upstream's safety model is intact, and this fork rebuilds a highly optimized search loop around what modern GPUs are actually fast at: an RTX 5090 searches **5.8 GH/s** (over **3x** faster on the same hardware).

Supports finding leading zeros (`0x000000000000...`), arbitrary prefixes/suffixes (`0xdeadbeef...`), a number of zero bytes (gas optimized), a contract landing on a chosen prefix, and more.\
This fork also adds Bitcoin native SegWit (`bc1q…`) addresses, CREATE2 and CREATE3 salt mining, floating pattern masks, streamed results above a score bar, and an autotuner that finds the right flags for whichever card it's running on.

## Safe by design

profanity2 never generates, holds, or prints Ethereum private keys.\
It is perfectly safe to run on hardware you don't own or trust, such as renting cheap GPUs on [vast.ai](https://vast.ai) or [Salad](https://salad.com).

The original `profanity` had a [critical vulnerability](https://blog.1inch.io/a-vulnerability-disclosed-in-profanity-an-ethereum-vanity-address-tool): weak randomness let attackers recover private keys from the addresses it made. profanity2's answer, which this fork keeps unchanged, is to take the secret out of the program entirely. You give it a **public** key with `-z`, it searches over offsets from that key, and what it prints is a scalar to **combine with your own private key**. This result is otherwise worthless to anyone who doesn't hold your half.

A CREATE2 search carries no secret: the address is determined by the factory, the init code, and a salt anyone may pick. To protect against front-running, you can restrict generated salts to be used only from your wallet.

## Best performance

All measured on an RTX 5090; see the [Benchmarks](#benchmarks) section for other cards.

- **Six addresses per EC point (+96%)** via the secp256k1 curve's automorphisms: Elliptic-Curve cryptography is slow compared to deriving additional points from an existing public key. This fork checks all automorphic groups for each point, which only need a keccak hash and scoring.
- **Two-level Montgomery batch inversion (+27%)**: a work group cooperates on one modular inverse instead of each work item computing its own, amortizing the most expensive operation in the loop. Opt-in with `-S` and `-G` as it depends the most on recent GPU architectures — see [Compromises](#compromises).
- **Inline PTX multiprecision on NVIDIA (+12%)**: OpenCL C cannot name the carry flag, so portable multiprecision code detects every carry by comparison. NVIDIA's OpenCL frontend accepts inline PTX, which can. The kernel detects the compiler and uses a PTX implementation of its two innermost routines to speedup modular multiplication.
- **Specialized keccak (+4%)**: the first and final rounds are truncated depending on what the program actually hashes (account, contract, CREATE2), as most of the state is known-zero, so generic rounds waste work proving it.
- **Fused kernels, reduced launches (+3%)**: point iteration, automorphic transforms, hashing, and scoring all run as a single kernel instead of a chain, keeping intermediate state out of global memory. You can opt-in to run several point iterations within the same kernel to further amortize launches.
- **Faster start-up (-72%)**: initial seeding is under a second even for 33M points, kernels are compiled only for the specific scorer and target actually in use, and the compiled-kernel cache is reused across identical cards, so you can start searching addresses instantly on a fresh machine.

## Features

**Pattern modes** — every mode scores candidates, and the search prints the best it has seen (or, with `--min-score`, everything above a bar you set):

| mode | finds |
| --- | --- |
| `--matching <mask>` | an exact hex pattern; non-hex characters are wildcards. A 40-character mask is anchored where written, a shorter one floats anywhere in the address |
| `--leading <c>` | as many leading repetitions of one character as possible |
| `--zeros`, `--letters`, `--numbers` | as many characters of that class as possible, anywhere |
| `--zero-bytes` | as many `00` bytes as possible — addresses that are cheap as calldata |
| `--range`, `--leading-range` | characters inside a hex range you set with `-m`/`-M` |
| `--mirror` | an address mirrored around its center |
| `--leading-doubles` | leading pairs of identical characters |
| `--bech32 <mask>` | a Bitcoin `bc1q…` address matching a bech32 pattern, `?` as the wildcard; anchored at 38 characters, floating below |
| `--bech32-count <c>` | as many of one bech32 character as possible in a `bc1q…` address |

**Reporting** — by default only a result beating the best so far is printed,
which is what you want when hunting the best available. When you know exactly
what you want, `--min-score` pins the bar instead: every address at or above it
is streamed for as long as the program runs, which is what a filter of your own
(EIP-55 capitalisation, say) needs on its input.

**Targets** — every mode above works against an account address, against the
address of the account's first deployed contract (`--contract`), and against a
CREATE2 deployment (`--create2` + `--init-code-hash`, with `--caller` to pin
the salt's first 20 bytes the way front-running-proof factories require). The
CREATE2 search covers the same ground as
[create2crunch](https://github.com/0age/create2crunch), with all of the scoring
modes above on top. A CREATE3 deployment (`--create3`) is scored too: the
address the factory's proxy deploys to, which no init code decides, with
`--salt-hash packed|abi` and `--sender` for the factories that hash the salt
with their caller first (ZeframLou's CREATE3Factory, CreateX, Axelar). A salt
hashed that way costs three keccaks rather than CREATE3's two and CREATE2's one.
`--salt-tail` fixes the salt's second half instead of its first, for factories
that fill it in themselves — 1inch's Address NFT, whose `mint` takes the first
16 bytes as its "magic". `--nonces N` scores each proxy at its first N nonces rather
than at nonce 1, for a factory that lets the deployer pick (Many Zeros mints
with a nonce and deploys at that plus one): one CREATE2 hash is then worth N
addresses, which makes such a search about as fast as a CREATE2 one.

**Bitcoin** — `--bech32` and `--bech32-count` (or `--bitcoin` with
`--benchmark`) search for a native SegWit address: each key is hashed with
SHA-256 and RIPEMD-160 instead of keccak, and graded on the 38 bech32
characters after `bc1q`, the six-character checksum included. Only the hash
and the scoring differ, so the point arithmetic, `--variants` and the key
derivation below are exactly those of an Ethereum search. The checksum is
worked out only when a pattern can reach it, so an anchored prefix is the
cheapest search. Every fixed character multiplies the expected time by 32
rather than 16, but each address is cheaper: SHA-256 and RIPEMD-160 are 32-bit
work a GPU does natively, where keccak's 64-bit lanes are emulated. On an RTX
5090 a bech32 prefix searched **8.6 GH/s** and a floating pattern 6.2 GH/s,
against 4.7 GH/s for a hex prefix on the same flags; `--benchmark --bitcoin`
reaches 9.8 GH/s at `-i 255 -I 16384 -S 16 -G 256 -V 6`, which
`./autotune.py --target bitcoin` found to be the peak there.

**Six addresses per point** (`--variants`) — secp256k1 has exactly six
automorphisms, maps that turn one point into another with no point arithmetic:
the point itself, its negation, its two images under the curve's endomorphism,
and their negations. `--variants 6` scores all six addresses per point
addition, paying only a keccak and a cheap modular operation for each extra
one. This nearly doubles throughput on an RTX 5090 and is the single biggest
win in the fork.

**Practicalities** — multiple GPUs are used automatically (`-s` skips one);
`--cpu` runs on a CPU OpenCL runtime like PoCL for machines with no usable GPU;
a Docker image runs on rented machines with nothing to install; and
`./autotune.py` measures its way to the right performance flags for your card.

### New capabilities

- `--matching` masks that float: a mask shorter than 40 characters is looked
  for anywhere in the address (upstream masks matched only where written), and
  padding one out with wildcards anchors it — prefix, suffix, or both ends.
- `--min-score` streamed reporting, replacing upstream's `--exact` — it works
  with every scoring mode, not just masks.
- `--create2` salt mining with `--init-code-hash` and `--caller`.
- `--create3` salt mining with `--salt-hash` and `--sender`.
- Bitcoin native SegWit addresses with `--bech32` and `--bech32-count`.
- `--variants`, `-S`/`-G`, `-R` performance controls.
- `--cpu` for machines without a GPU.
- `./autotune.py`, which measures the right flags instead of guessing them.
- A test suite (`tests/`) proving the specialised kernels bit-exact against
  portable ones and a host-side big-integer reference, plus an A/B benchmark
  image (`bench/`) that runs two revisions alternately on one GPU so a change
  can be judged without trusting two rented machines to be equally fast.

## Compromises

The speed above was bought with specific trade-offs. None of them make the
program wrong on other hardware — correctness is covered by tests everywhere —
but they say where it is fast.

**It is tuned on recent NVIDIA cards.** The measuring and tuning behind this
fork happened specifically for RTX 5090 configurations. The inline PTX path is
NVIDIA-only by nature (other vendors take the portable path automatically, and
`make CDEFINES=-DPROFANITY_NO_PTX` forces it everywhere if a driver ever
misbehaves). AMD and Intel GPUs build and run — upstream's ROCm fixes are
included — but the tuning attention has gone to NVIDIA. Optimal parameters
vary from a card to the next. That is why `autotune.py` exists.

**Defaults are portable, not fast.** Out of the box the program runs the safe
configuration everywhere. The headline numbers need the tuned flags, and the
right ones vary by card by more than any default could cover — run
`./autotune.py` once per machine (~20–30 minutes) and use what it prints.

**Peak throughput costs start-up time.** Large inversion strips make the OpenCL
compile long: on the 4090, `-S 32` compiles in 73s cold against 34s with
two-level inversion off, and searches 3.2% faster than `-S 16` (50s). The
break-even is around thirteen minutes of searching — for long hunts take the
bigger strip, for short ones the smaller. Warm starts are ~2s regardless,
because the driver caches compiled kernels.

**Five results in six need one extra step.** Above `--variants 1`, most
results come from a transformed point, and the printed scalar needs a negation
and/or a multiplication by λ after being added to your seed key. Each result
line says which (see [Deriving the private key](#4-derive-the-final-private-key));
skip the step and you hold a valid key to the *wrong* address, so always check
the derived address against the printed one. At the default `--variants 1`
nothing changes and nothing can be gotten wrong.

**It cuts corners a general keccak cannot.** The hash kernels compute exactly
what an Ethereum address needs and not a bit more — truncated final round,
sparse first round per absorb layout. `tests/` proves them equivalent to the
portable implementations on every input the tests can think of; run those tests
on the card you intend to mine with.

## Benchmarks

| GPU | account | `--contract` | `--create2` | recommended flags |
| --- | --- | --- | --- | --- |
| RTX 5090 | 5.8 GH/s | 3.1 GH/s | 6.2 GH/s | `-i 510 -I 65536 -S 64 -G 128 -V 6` |
| RTX 4090 | 4.0 GH/s | 2.1 GH/s | 4.6 GH/s | `-i 340 -I 131072 -S 32 -G 128 -V 6` |
| RTX 5080 | 3.0 GH/s | 1.6 GH/s | 3.0 GH/s | `-i 510 -I 131072 -S 64 -G 128 -V 6` |
| RX 7900 XTX | 1.7 GH/s | 938 MH/s | 2.1 GH/s | `-I 32768 -S 16 -G 128 -V 6` |
| RTX 5070 | 1.7 GH/s | 918 MH/s | 1.7 GH/s | `-I 65536 -S 32 -G 128 -V 6` |
| RTX 3070 | 986 MH/s | 528 MH/s | 1.1 GH/s | `-I 131072 -S 32 -G 512 -V 6` |
| RTX 3060 | 680 MH/s | 359 MH/s | 753 MH/s | `-I 65536 -S 64 -G 128 -V 6` |
| GTX 1070 | 413 MH/s | 184 MH/s | 655 MH/s | `-I 16384 -S 64 -G 128 -V 6` |
| Apple M2<br/>(10-core GPU) | 95 MH/s | 49 MH/s | 135 MH/s | `-S 16 -G 256 -V 6` |

Figures above are per card, and multiple GPUs are used automatically and scale near-linearly.\
For example, **45 GH/s** was measured on an eight-card RTX 5090 machine.

Before a long search, run `./autotune.py` to find your own optimal flags.

## Quick start

### 1. Make a seed key

Generate a fresh keypair with openssl (remove the `04` prefix from the public
key; keep the private key to yourself):

```bash
openssl ecparam -genkey -name secp256k1 -text -noout -outform DER | xxd -p -c 1000 | sed 's/41534e31204f49443a20736563703235366b310a30740201010420/Private Key: /' | sed 's/a00706052b8104000aa144034200/\'$'\nPublic Key: /'
```

Or derive the public key from a private key you already have:

```bash
openssl ec -inform DER -text -noout -in <(cat <(echo -n "302e0201010420") <(echo -n "PRIVATE_KEY_HEX") <(echo -n "a00706052b8104000a") | xxd -r -p) 2>/dev/null | tail -6 | head -5 | sed 's/[ :]//g' | tr -d '\n' && echo
```

The 128-character public key is the mandatory `-z` argument (`--create2`
searches don't want one). The examples below abbreviate it:

```bash
export PUBLIC_KEY="HEX_PUBLIC_KEY_128_CHARS_LONG"
```

### 2. Build, or use Docker

```bash
# macOS (Intel and Apple Silicon) — OpenCL ships with the system
xcode-select --install && make

# Ubuntu / Linux — see docs/BUILD_UBUNTU.md for driver setup
sudo apt install -y build-essential opencl-headers ocl-icd-opencl-dev clinfo
make

# Windows — see docs/BUILD_WINDOWS.md (MSYS2/MinGW-w64 or a vendor SDK)
```

Both produce `profanity2.x64` in the repository root. Or skip building: CI
publishes an image with the OpenCL runtime baked in, so a rented GPU machine
needs nothing installed —

```bash
docker run --rm --gpus all ghcr.io/codesensus-org/profanity2:latest --matching dead -z $PUBLIC_KEY
```

[docs/VASTAI.md](docs/VASTAI.md) walks through renting a GPU on vast.ai and
running the image there. Since the tool only ever sees your public key, the
machine does not have to be yours.

### 3. Run a search

```bash
# "dead" anywhere in the address
./profanity2.x64 --matching dead -z $PUBLIC_KEY

# Prefix: pad the mask to 40 characters to anchor it
./profanity2.x64 --matching deadXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX -z $PUBLIC_KEY

# Suffix, or both ends at once
./profanity2.x64 --matching XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX999999 -z $PUBLIC_KEY
./profanity2.x64 --matching 1111XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX2222 -z $PUBLIC_KEY

# As many leading zeros as possible, printed as the record improves
./profanity2.x64 --leading 0 -z $PUBLIC_KEY

# Every match streamed, not just record-breakers: a 4-char mask scores 4
./profanity2.x64 --matching dead --min-score 4 -z $PUBLIC_KEY

# The account whose first deployed contract gets the vanity address
./profanity2.x64 --contract --leading 0 -z $PUBLIC_KEY

# A CREATE2 salt: no key, no -z, the factory and init code decide the address
export FACTORY="0x4e59b44847b379578588920ca78fbf26c0b4956c"
export INIT_CODE_HASH="0x21c35dbe1b344a2488cf3321d6ce542f8e9f305544ff09e4993a62319a497c1f"
./profanity2.x64 --create2 $FACTORY --init-code-hash $INIT_CODE_HASH --zero-bytes
./profanity2.x64 --create2 $FACTORY --init-code-hash $INIT_CODE_HASH \
    --caller 0xYOUR_ADDRESS --matching deadXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX --min-score 4

# A 1inch Address NFT: the tail is the low 16 bytes of keccak256(your address),
# and the first 16 bytes of the printed salt are the magic to mint(bytes16) with
./profanity2.x64 --create3 0x1ADD4E55ecEffd795B01d22203D280c93A2F1dc3 \
    --salt-tail $(cast keccak 0xYOUR_ADDRESS | cut -c35-) --matching dead --min-score 4

# A CREATE3 salt for CreateX, which only you can deploy with, to the same
# address on every chain, whatever the contract turns out to be
./profanity2.x64 --create3 0xba5Ed099633D3B313e4D5F7bdc1305d3c28ba5Ed --salt-hash abi \
    --sender 0xYOUR_ADDRESS --caller 0xYOUR_ADDRESS --matching dead --min-score 4

# A Bitcoin address: bc1qcafe… (the 38 characters after bc1q, ? as wildcard)
./profanity2.x64 --bech32 'cafe??????????????????????????????????' --min-score 4 -z $PUBLIC_KEY
./profanity2.x64 --bech32 'l7l' --min-score 3 -z $PUBLIC_KEY
```

Every additional fixed character multiplies the expected search time by 16,
or by 32 for a bech32 one.

For CREATE2: the init code hash is the keccak256 of the **init code** — the
bytes handed to CREATE2, constructor arguments included — not of the deployed
runtime code. Get it wrong and the search runs at full speed toward addresses
that will never exist. The printed salt is the full 32 bytes to deploy with;
verifying it needs one keccak (`keccak256(0xff ++ factory ++ salt ++
init_code_hash)`, last 20 bytes) — do that before using it.

For CREATE3: the salt hash has to be the factory's own, or the address is one it
will never deploy to. Ask the factory where the printed salt goes before using
it — CreateX's `computeCreate3Address(keccak256(abi.encode(sender, salt)))`,
CREATE3Factory's `getDeployed(sender, salt)` — or simulate the deployment from
the sender.

### 4. Derive the final private key

A result line prints a scalar. Add it to the private key behind your `-z`,
modulo the curve order — **never in an online calculator**:

```python
n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
"%064x" % ((SEED_PRIVATE_KEY + PRINTED_SCALAR) % n)
```

The result must be used as a **64-character** hex string — `"%064x"` pads the
leading zeros that about 1 sum in 16 needs and that `hex()` and `bc` silently
drop.

Under `--variants` the word before the scalar says which transform the sum needs. Here is the exact command for each. Pick the line whose
comment matches the printed word:

```python
n   = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
lam = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72  # λ
s   = SEED_PRIVATE_KEY + PRINTED_SCALAR

"%064x" % (s % n)                # Private
"%064x" % (-s % n)               # PrivateNegated
"%064x" % (lam * s % n)          # PrivateLambda
"%064x" % (-lam * s % n)         # PrivateLambdaNegated
"%064x" % (lam * lam * s % n)    # PrivateLambda2
"%064x" % (-lam * lam * s % n)   # PrivateLambda2Negated
```

These must run in Python (or another language with big integers and a
non-negative `%`) — the negated lines rely on Python's `%` mapping negative
values into `[0, n)`.

Skipping the transform leaves a perfectly valid key to a different address, so
always verify: import the derived key into a wallet and check the address
matches the one on the result line before sending anything to it. At the
default `--variants 1` only `Private` ever appears.

For a `bc1q…` result the private key is derived exactly the same way. A
Bitcoin wallet wants it as WIF, compressed: the 32 bytes with `0x80` in front
and `0x01` behind, Base58Check-encoded (it starts with `K` or `L`). Import it
as a native SegWit (P2WPKH) key and check the wallet shows the address on the
result line.

## Tuning your machine

The performance flags vary by card by more than any default can cover, so
measure rather than guess:

```bash
./autotune.py                 # ~20–30 minutes, prints the flags to use
./autotune.py --target create2  # tune the CREATE2 kernel instead, for salt mining
./autotune.py --cpu --quick   # a few minutes, to see what it does
```

It hill-climbs each flag along a ladder of sensible values, probes the coupled
pairs (`-S`/`-G`, `-i`/`-I`) diagonally for the ridge moves a one-flag-at-a-time
climb cannot follow, and ends by printing every chosen value against its
neighbours — the evidence that the answer is a peak rather than where the
search happened to stop. Measurements are adaptive: the clock starts at each
run's first speed line so cold kernel compiles cost nothing, clearly slower
configurations are cut off within seconds, and only near-ties are watched at
full length. Speeds are in addresses per second, so `--variants` counts
compare directly.

It closes by measuring the chosen flags against all three hashing targets —
account, `--contract`, `--create2` — which is where the three speed columns of
the table above come from. The tune itself aims at the account kernel unless
`--target` says otherwise; a CREATE2 search iterates salts rather than points,
ignores `-V` and two-level inversion entirely, and usually wants a much larger
`-I`, so serious salt mining deserves its own `--target create2` run.

The flags it tunes, briefly (see `./profanity2.x64 --help` for everything):

- `-V, --variants <1–6>` — addresses scored per point addition.
- `-S`/`-G` — two-level inversion: points per work item, work items sharing
  one inverse. Opt-in because it is much faster on some cards and much slower
  on others; `-S` alone sets the compile time.
- `-i`/`-I` — inverse batch size and how many run in parallel; `-i * -I` is
  the points a round covers (keep `-I` small on `--cpu`, seeding scales with it).
- `-R, --rounds` — point additions per launch; amortizes launch overhead,
  which a big launch doesn't have. Measured within noise on a 4090.

Two tuning facts worth knowing before trusting a quick manual sweep: the `-G`
axis is **not monotonic** (on the 4090, 256 loses to both 128 and 512, so a
hill climb that steps past 128 stops short of the best value — autotune walks
that ladder in full), and `-S`/`-G` are not interchangeable ways to buy the
same batch size (`(16, 128)` and `(8, 256)` share an inverse across the same
2048 points and measure 12.6% apart).

## Tests

Correctness and micro-benchmarks live in `tests/` and need an OpenCL runtime
(PoCL is enough — they run on a CPU):

```bash
cd tests && make && cd ..
./tests/test_correctness_ptx.x64      # PTX vs portable multiprecision, bit-exact
./tests/test_keccak_equiv.x64         # sparse keccak vs the generic rounds
./tests/test_scoring.x64              # every scoring mode
./tests/test_bitcoin.x64              # HASH160, bech32 layout and checksum, bech32 scorers
./tests/test_kernel_args.x64          # host argument indices vs the kernels' parameters
./tests/test_results.x64              # runs ./profanity2.x64; every printed key and score checked
./tests/bench_mod_mul_ptx.x64         # what the PTX path is worth in isolation
```

On non-NVIDIA devices the PTX tests report there was nothing to compare and
pass — run them on the card you intend to mine with. For comparing two
revisions of the program itself, [bench/](bench/README.md) builds an image that
runs both alternately on the same GPU.

## Usage

`./profanity2.x64 --help` documents every flag, including the device controls
(`-s` to skip a device, `-C`/`--cpu` for CPU OpenCL, `-n` to skip the kernel
cache) and the exact semantics of each scoring mode.

If you have run an older version before, delete the `cache-opencl.*` files (or
pass `--no-cache` once) so the OpenCL program is rebuilt with the new kernels.

## Credits and license

- Original `profanity` by Johan Gustafsson.
- `profanity2`, the safe-by-design rework, by [1inch Network](https://github.com/1inch/profanity2).
- The keccak final-round truncation technique comes from
  [0age's create2crunch](https://github.com/0age/create2crunch).

Always verify that a derived private key corresponds to the printed address by
importing it into a wallet of your choice before using it. This program cuts
corners for speed by design and, like any software, may contain bugs.

Licensed under the [MIT License](LICENSE).
