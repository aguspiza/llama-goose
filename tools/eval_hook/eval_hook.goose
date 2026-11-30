// A program's eval callback: the scheduler hands each node it runs to the
// program's export fn eval_hook_node, through the few lines of eval_hook.c.
// The callback runs inside an extern call, so it must make nothing on a data
// stack (ADR 0008).
// port-of: tools/imatrix/imatrix.cpp (ik_collect_imatrix)
// port-of: tools/cvector-generator/cvector-generator.cpp (cb_eval)
import std;
import ggml from "../../ggml";
namespace eval_hook;

extern fn set(sched: ggml::Sched) = "eval_hook_set";
