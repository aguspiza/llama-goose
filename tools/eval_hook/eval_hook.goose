// A program's eval callback: the scheduler hands each node it runs to the
// program's export fn eval_hook_node, through the few lines of eval_hook.c.
// The callback runs inside an extern call, so it must make nothing on a data
// stack (ADR 0008).
//
// Goose v2026.5 no longer allows this re-entry: an export that C calls while
// Goose code waits in an extern call stops the program (aardappel/goose#322,
// closed as not supported; commit e5dae68). The port stays on v2026.4 until
// one of these is available or decided, and then moves to it:
// - an opt-in clause, `extern fn ... calls "eval_hook_node"`, on the externs
//   that run a graph (aardappel/goose#423, proposed, not yet accepted);
// - the two callbacks (imatrix's collector, cvector-generator's) in C, which
//   goes against ADR 0008.
// port-of: tools/imatrix/imatrix.cpp (ik_collect_imatrix)
// port-of: tools/cvector-generator/cvector-generator.cpp (cb_eval)
import std;
import ggml from "../../ggml";
namespace eval_hook;

extern fn set(sched: ggml::Sched) = "eval_hook_set";
