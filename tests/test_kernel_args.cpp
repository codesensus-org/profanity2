/* test_kernel_args.cpp
 * ====================
 * Checks that the argument indices the host sets the scoring kernels' arguments
 * at (../kernelargs.hpp) are the positions profanity.cl really declares those
 * parameters at, by asking the compiled program what each parameter is called.
 *
 * OpenCL binds kernel arguments by position and checks nothing but the size, so
 * an index that has drifted puts the value in the wrong parameter without an
 * error. A uchar meant for scoreMax went into bAppend this way for five months
 * (see kernelargs.hpp), and the searches printed results that were not real.
 *
 * Every iterate and CREATE2 scoring kernel in the program is checked, not just
 * one, since each scorer's kernel is stamped out of the same macro and it is
 * the macro this is about.
 *
 * Build & run (see tests/Makefile), from the repository root:
 *   cd tests && make && cd .. && ./tests/test_kernel_args.x64
 */

#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "testutil.hpp"

#include "../kernelargs.hpp"

struct Expected {
	cl_uint index;
	const char * name;
};

// What each named index has to be called in the kernel. The enums and the
// parameter names are two separate spellings of the same list. A test that
// worked from either one alone would pass whatever the other said.
static const Expected g_iterate[] = {
	{ ITERATE_ARG_DELTA_X, "pDeltaX" },
	{ ITERATE_ARG_PREV_LAMBDA, "pPrevLambda" },
	{ ITERATE_ARG_RESULT, "pResult" },
	{ ITERATE_ARG_DATA1, "data1" },
	{ ITERATE_ARG_DATA2, "data2" },
	{ ITERATE_ARG_SCORE_MAX, "scoreMax" },
	{ ITERATE_ARG_APPEND, "bAppend" },
	{ ITERATE_ARG_CONTRACT, "bContract" },
};

static const Expected g_create2[] = {
	{ CREATE2_ARG_RESULT, "pResult" },
	{ CREATE2_ARG_DATA1, "data1" },
	{ CREATE2_ARG_DATA2, "data2" },
	{ CREATE2_ARG_SCORE_MAX, "scoreMax" },
	{ CREATE2_ARG_APPEND, "bAppend" },
	{ CREATE2_ARG_TEMPLATE, "pTemplate" },
	{ CREATE2_ARG_COUNTER_BASE, "counterBase" },
};

static const Expected g_create3[] = {
	{ CREATE3_ARG_RESULT, "pResult" },
	{ CREATE3_ARG_DATA1, "data1" },
	{ CREATE3_ARG_DATA2, "data2" },
	{ CREATE3_ARG_SCORE_MAX, "scoreMax" },
	{ CREATE3_ARG_APPEND, "bAppend" },
	{ CREATE3_ARG_TEMPLATE, "pTemplate" },
	{ CREATE3_ARG_SALT, "pSalt" },
	{ CREATE3_ARG_COUNTER_BASE, "counterBase" },
};

static std::string argName(cl_kernel kernel, const cl_uint index) {
	size_t size = 0;
	clCheck(clGetKernelArgInfo(kernel, index, CL_KERNEL_ARG_NAME, 0, NULL, &size), "clGetKernelArgInfo(size)");
	std::string name(size, '\0');
	clCheck(clGetKernelArgInfo(kernel, index, CL_KERNEL_ARG_NAME, size, &name[0], NULL), "clGetKernelArgInfo");
	name.resize(name.find('\0') == std::string::npos ? name.size() : name.find('\0'));
	return name;
}

template <size_t N>
static int checkKernel(cl_program program, const std::string & kernelName, const Expected (&expected)[N], const cl_uint count) {
	cl_int err;
	cl_kernel kernel = clCreateKernel(program, kernelName.c_str(), &err);
	clCheck(err, ("clCreateKernel " + kernelName).c_str());

	int failures = 0;

	cl_uint numArgs = 0;
	clCheck(clGetKernelInfo(kernel, CL_KERNEL_NUM_ARGS, sizeof(numArgs), &numArgs, NULL), "clGetKernelInfo(NUM_ARGS)");
	if (numArgs != count || N != count) {
		std::printf("FAIL %s: takes %u arguments, kernelargs.hpp names %u and this test expects %zu\n", kernelName.c_str(), numArgs, count, N);
		++failures;
	}

	for (const Expected & e : expected) {
		if (e.index >= numArgs) {
			std::printf("FAIL %s: index %u (%s) is past its last argument\n", kernelName.c_str(), e.index, e.name);
			++failures;
			continue;
		}

		const std::string actual = argName(kernel, e.index);
		if (actual != e.name) {
			std::printf("FAIL %s: argument %u is %s, but the host sets it as %s\n", kernelName.c_str(), e.index, actual.c_str(), e.name);
			++failures;
		}
	}

	clReleaseKernel(kernel);
	return failures;
}

int main() {
	// Without this the names are the implementation's to discard, and asking
	// for them is an error rather than an empty answer.
	ClSetup s = clSetup(" -cl-kernel-arg-info");

	size_t size = 0;
	clCheck(clGetProgramInfo(s.program, CL_PROGRAM_KERNEL_NAMES, 0, NULL, &size), "clGetProgramInfo(size)");
	std::string names(size, '\0');
	clCheck(clGetProgramInfo(s.program, CL_PROGRAM_KERNEL_NAMES, size, &names[0], NULL), "clGetProgramInfo");
	names.resize(names.find('\0') == std::string::npos ? names.size() : names.find('\0'));

	int failures = 0;
	int iterate = 0;
	int create2 = 0;
	int create3 = 0;

	std::stringstream ss(names);
	std::string name;
	while (std::getline(ss, name, ';')) {
		if (name.rfind("profanity_iterate_score_", 0) == 0) {
			failures += checkKernel(s.program, name, g_iterate, ITERATE_ARG_COUNT);
			++iterate;
		} else if (name.rfind("profanity_create2_score_", 0) == 0) {
			failures += checkKernel(s.program, name, g_create2, CREATE2_ARG_COUNT);
			++create2;
		} else if (name.rfind("profanity_create3_score_", 0) == 0) {
			failures += checkKernel(s.program, name, g_create3, CREATE3_ARG_COUNT);
			++create3;
		}
	}

	// A program with none of either would pass everything above by checking
	// nothing, which is what renaming the kernels would quietly turn this into.
	if (iterate == 0 || create2 == 0 || create3 == 0) {
		std::printf("FAIL found %d iterate, %d CREATE2 and %d CREATE3 scoring kernels; expected some of each\n", iterate, create2, create3);
		++failures;
	}

	std::printf("%d iterate, %d CREATE2 and %d CREATE3 scoring kernels checked: %s\n", iterate, create2, create3, failures ? "FAIL" : "PASS");
	return failures ? 1 : 0;
}
