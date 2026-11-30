// llama-imatrix's eval callback: the scheduler hands each node it runs to
// tools/imatrix.goose's collector (its export fn imatrix_collect), through
// the few lines of imatrix_hook.c.
// port-of: tools/imatrix/imatrix.cpp (ik_collect_imatrix)
import std;
import ggml from "../../ggml";
namespace imatrix_hook;

extern fn set(sched: ggml::Sched) = "imatrix_hook_set";
