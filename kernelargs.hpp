#ifndef HPP_KERNELARGS
#define HPP_KERNELARGS

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

// Where the two scoring kernels in profanity.cl take each of their arguments.
// OpenCL binds an argument by position alone, so a host that sets the wrong one
// gets no error: the value lands in whatever the kernel declares there instead.
// That is how 02637fc broke the result buffer. It took a buffer out of the
// iterate kernel's arguments and moved scoreMax from sixth to fifth, but the
// one place that raises the bar mid-run went on writing the sixth, which is
// bAppend. From the first improving result on, every kernel appended its hashes
// into slots 1 to 40, and the host read slot 40 as a score of 40.
//
// So every index is named here, once, and tests/test_kernel_args.cpp checks
// each name against the parameter the compiled kernel really has at that
// position, so the two cannot drift apart unnoticed again.

// profanity_iterate_score_*
enum IterateArg : cl_uint {
	ITERATE_ARG_DELTA_X,
	ITERATE_ARG_PREV_LAMBDA,
	ITERATE_ARG_RESULT,
	ITERATE_ARG_DATA1,
	ITERATE_ARG_DATA2,
	ITERATE_ARG_SCORE_MAX,
	ITERATE_ARG_APPEND,
	ITERATE_ARG_CONTRACT,
	ITERATE_ARG_COUNT
};

// profanity_create2_score_*
enum Create2Arg : cl_uint {
	CREATE2_ARG_RESULT,
	CREATE2_ARG_DATA1,
	CREATE2_ARG_DATA2,
	CREATE2_ARG_SCORE_MAX,
	CREATE2_ARG_APPEND,
	CREATE2_ARG_TEMPLATE,
	CREATE2_ARG_COUNTER_BASE,
	CREATE2_ARG_COUNT
};

// profanity_create3_score_*: CREATE2's, with the salt's hash template before
// the counter. Everything in front of it is where CREATE2 has it, so the
// arguments the two share are set through the CREATE2 names.
enum Create3Arg : cl_uint {
	CREATE3_ARG_RESULT,
	CREATE3_ARG_DATA1,
	CREATE3_ARG_DATA2,
	CREATE3_ARG_SCORE_MAX,
	CREATE3_ARG_APPEND,
	CREATE3_ARG_TEMPLATE,
	CREATE3_ARG_SALT,
	CREATE3_ARG_COUNTER_BASE,
	CREATE3_ARG_COUNT
};

static_assert((cl_uint) CREATE3_ARG_TEMPLATE == (cl_uint) CREATE2_ARG_TEMPLATE
	&& (cl_uint) CREATE3_ARG_SCORE_MAX == (cl_uint) CREATE2_ARG_SCORE_MAX
	&& (cl_uint) CREATE3_ARG_APPEND == (cl_uint) CREATE2_ARG_APPEND, "CREATE3 takes CREATE2's arguments first");

#endif /* HPP_KERNELARGS */
