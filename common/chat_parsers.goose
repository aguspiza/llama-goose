// llama.cpp's dedicated chat handlers: the templates the autoparser cannot
// read get a prompt and output parser of their own. detect picks the
// handler from the template's source, in llama.cpp's order.
// port-of: common/parsers/parsers.cpp, common/chat.cpp (common_chat_template_detect_params_init)
// port-of: common/parsers/apertus.cpp common/parsers/olala.cpp
// port-of: common/parsers/cohere2moe.cpp common/parsers/deepseek.cpp common/parsers/functionary-v3-2.cpp common/parsers/gemma4.cpp
// port-of: common/parsers/gigachat-v3.cpp common/parsers/gpt-oss.cpp common/parsers/harmony-xml.cpp common/parsers/inkling.cpp
// port-of: common/parsers/k2-horizon.cpp common/parsers/kimi-k2.cpp common/parsers/kimi-k3.cpp common/parsers/lfm2.cpp common/parsers/ling3.cpp
// port-of: common/parsers/llm-jp-harmony.cpp common/parsers/minicpm5.cpp common/parsers/minimax-m3.cpp common/parsers/ministral3.cpp
// port-of: common/parsers/muse-glimmer.cpp common/parsers/muse-spark.cpp common/parsers/qwen3-coder.cpp common/parsers/translate-gemma.cpp
import std;
import exception;
import os;
import .jinja;
import .json_schema;
import .peg;
import .chat_peg;
import .chat_render;

namespace chat_parsers;

fn handler_name(h: chat_render::Handler) -> const u8[:] {
    return match h {
        Ministral3 => "Ministral 3", LlmJpHarmony => "LLM-jp Harmony", HarmonyXml => "Harmony XML", GptOss => "GPT-OSS",
        MuseSpark => "Muse Spark", MuseGlimmer => "Muse Glimmer", FunctionaryV3_2 => "Functionary v3.2", KimiK2 => "Kimi K2",
        KimiK3 => "Kimi K3", K2Horizon => "K2 Horizon", Ling3 => "Ling 3", Cohere2moe => "Cohere2 MoE", Lfm2 => "LFM2",
        Lfm2_5 => "LFM2.5", GigachatV3 => "GigaChat v3", MinimaxM3 => "MiniMax M3", DeepseekV3_2 => "DeepSeek V3.2",
        Gemma4 => "Gemma 4", Minicpm5 => "MiniCPM5", TranslateGemma => "TranslateGemma", Qwen3Coder => "Qwen3-Coder",
        Apertus1_5 => "Apertus 1.5", Olala => "Olala",
        None, Inkling => "?",
    };
}

// is_lfm2_template
fn is_lfm2(src: const u8[:]) -> bool { find(src, "<|tool_list_start|>") >= 0 && find(src, "<|tool_list_end|>") >= 0 }

// common_chat_template_detect_params_init: the handler, None for the autoparser.
fn detect(src: const u8[:]) -> chat_render::Handler {
    fn has(s: const u8[:]) -> bool { find(src, s) >= 0 }
    if has("You are Apertus 1.5 Omni") && has("<|inner_prefix|>") && has("<|tools_prefix|>") { return chat_render::Handler.Apertus1_5; }
    if has("[SYSTEM_PROMPT]") && has("[TOOL_CALLS]") && has("[ARGS]") && !has("[CALL_ID]") { return chat_render::Handler.Ministral3; }
    if has("chat_format=llm-jp-harmony-v1") { return chat_render::Handler.LlmJpHarmony; }
    if has("<|channel|>") && has("<|constrain|>xml") && has("rfl:parameter") { return chat_render::Handler.HarmonyXml; }
    if has("<|channel|>") { return chat_render::Handler.GptOss; }
    if has("to=commentary") && has("<|eom|>") { return chat_render::Handler.MuseSpark; }
    if has("<atem:function_calls>") && has("<|eom|>") { return chat_render::Handler.MuseGlimmer; }
    // Olala: <|channel_start|>{analysis,final,tools}<|content|>...<|channel_end|>, XML tool calls with JSON arguments
    if has("<|channel_start|>") && has("<toolcalls>") { return chat_render::Handler.Olala; }
    if has(">>>all") && has(">>>${recipient}") { return chat_render::Handler.FunctionaryV3_2; }
    if has("<|tool_calls_section_begin|>") && has("<|tool_call_begin|>") { return chat_render::Handler.KimiK2; }
    if has("<|open|>") && has("<|close|>") && has("<|end_of_msg|>") { return chat_render::Handler.KimiK3; }
    if has("<|ifm|im_start|>") && has("<ifm|tool_calls>") { return chat_render::Handler.K2Horizon; }
    if has("<role>ASSISTANT</role>") && has("<arg_key>") { return chat_render::Handler.Ling3; }
    if has("<|START_TEXT|>") && has("<|START_ACTION|>") { return chat_render::Handler.Cohere2moe; }
    if is_lfm2(src) { return chat_render::Handler.Lfm2; }
    if has("List of tools: ") && !has("<|tool_list_start|>") { return chat_render::Handler.Lfm2_5; }
    if has("<|role_sep|>") && has("<|message_sep|>") && !has("<|function_call|>") { return chat_render::Handler.GigachatV3; }
    if has("]<]minimax[>[") && has("<tool_call>") && has("<invoke name=") { return chat_render::Handler.MinimaxM3; }
    if (has("dsml_token") && has("DSML") && (has("function_calls") || has("tool_calls"))) || has("｜DSML｜ calls>") { return chat_render::Handler.DeepseekV3_2; }
    if has("'<|tool_call>call:'") { return chat_render::Handler.Gemma4; }
    if has("Tool usage guidelines:") && has("<function name=\"") && has("<param name=\"") { return chat_render::Handler.Minicpm5; }
    if has("[source_lang_code]") && has("[target_lang_code]") { return chat_render::Handler.TranslateGemma; }
    if has("<tool_call>") && has("<function=") && has("<parameter=") && !has("'<tool_call><function=' ~ tool_call.name ~ '>'") { return chat_render::Handler.Qwen3Coder; }
    if has("<|message_user|>") && has("<|content_image|>") { return chat_render::Handler.Inkling; }   // Inkling 1 and 2
    return chat_render::Handler.None;
}

var err: u8[>..] = [];
// whether the failure was the template's (a std::runtime_error in llama.cpp, not an invalid_argument)
var err_jinja = false;

// A template that fails to render: its error, as the handler's.
fn fail_render() {
    err_jinja = true;
    json_schema::fail(jinja::err);
}

// The mappers of the formats with their own.

//
// what the handlers share
//

var tools_v = -1;
var schema_v = -1;
var src_has_think = false;

fn has_tools() -> bool { tools_v >= 0 && json_schema::json_kind(tools_v) == json_schema::JsonKind.Array && json_schema::json_len(tools_v) > 0 }
fn has_response_format() -> bool { schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object && json_schema::json_len(schema_v) > 0 }

// The prompt (direct_apply_impl with the overrides, into chat_render's
// prompt) and the generation prompt (generation_prompt_impl, into gp). It
// throws json_schema::Fail.
fn render(t: chat_render::Template, g: chat_render::Gen, ov: chat_render::Override, gp: u8[>..]&) {
    var ok = false;
    fn body() {
        chat_render::generation_prompt(t, g, ov, gp);
        chat_render::direct_apply(t, g, ov);
        ok = true;
    }
    exception::try<jinja::Fail>(body);
    if !ok { fail_render(); }
}

// The grammar of the parser built, lazy or not.
fn build_grammar(lazy: bool) { build_grammar_as(lazy, lazy); }

// The grammar the parser builds lazy (build_lazy), and whether the sampler
// treats it as lazy: a grammar that scans for its triggers itself runs from
// the first token.
fn build_grammar_as(grammar_lazy: bool, build_lazy: bool) {
    chat_render::grammar_lazy = grammar_lazy;
    json_schema::begin_grammar();
    peg::build_grammar(chat_render::parser, build_lazy);
    json_schema::end_grammar(chat_render::grammar);
}

fn preserve(s: const u8[:]) { chat_render::list_push(chat_render::preserved_tokens, s); }

// A function tool (foreach_function's test).
fn function_of(i: i64) -> i64 {
    let tool = json_schema::json_at(tools_v, i);
    let ty = chat_peg::jget(tool, "type");
    if ty < 0 || chat_peg::jstr(ty) != "function" || json_schema::json_kind(ty) != json_schema::JsonKind.String { return -1; }
    return chat_peg::jget(tool, "function");
}

//
// LFM2, LFM2.5 (lfm2.cpp)
//

fn init_lfm2(t: chat_render::Template, g: chat_render::Gen, tool_list_tokens: bool) {
    let TOOL_CALL_START = "<|tool_call_start|>";
    let TOOL_CALL_END = "<|tool_call_end|>";
    let THINK_START = "<think>";
    let THINK_END = "</think>";
    let GEN_PROMPT = "<|im_start|>assistant\n";
    // the reasoning as the "thinking" field the template reads
    var adjusted: u8[>..] = [];
    var ok = false;
    fn adjust() {
        jinja::reset();
        let arr = jinja::from_json(g.messages, 0);
        for i in jinja::arr_len(arr) {
            let m = jinja::arr_at(arr, i);
            let r = jinja::obj_get_name(m, "reasoning_content");
            if r >= 0 && jinja::kind(r) == jinja::ValKind.String { jinja::obj_set_name(m, "thinking", r); }
        }
        chat_render::dump(adjusted, arr);
        ok = true;
    }
    exception::try<jinja::Fail>(adjust);
    if !ok { fail_render(); }
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { has_messages: true, messages: adjusted, .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    preserve(TOOL_CALL_START);
    preserve(TOOL_CALL_END);
    preserve(THINK_START);
    preserve(THINK_END);
    if tool_list_tokens {
        preserve("<|tool_list_start|>");
        preserve("<|tool_list_end|>");
    }
    chat_render::thinking_start.append(THINK_START);
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None && find(chat_render::source(t), THINK_START) >= 0;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(GEN_PROMPT);
        gp.append(THINK_START);
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let generation_prompt = peg::literal(GEN_PROMPT);
    let end = peg::end();
    var reasoning = peg::eps();
    if extract {
        // optional(THINK_START + reasoning(until(THINK_END)) + THINK_END)
        let r = chat_peg::reasoning(peg::until(THINK_END));
        reasoning = peg::optional(peg::chain([peg::cs(THINK_START), peg::ci(r), peg::cs(THINK_END)]));
    }
    var root = -1;
    if !tools || g.tool_choice == chat_render::ToolChoice.None {
        if rf {
            let j = peg::json();
            let node = json_schema::build_document(schema_v);
            let response_format = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
            root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(response_format), peg::ci(end)]);
        } else {
            let c = chat_peg::content(peg::rest());
            root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c), peg::ci(end)]);
        }
    } else {
        // rule("tool-calls", trigger_rule("tool-call", literal(START) + python_style_tool_calls(...) + literal(END)))
        let l2 = peg::literal(TOOL_CALL_END);
        let ps = chat_peg::python_style_tool_calls(tools_v, g.parallel_tool_calls, true, true);
        let l1 = peg::literal(TOOL_CALL_START);
        let tool_calls = peg::rule("tool-calls", peg::trigger_rule("tool-call", peg::chain([peg::ci(l1), peg::ci(ps), peg::ci(l2)])), false);
        let content = chat_peg::content(peg::until(TOOL_CALL_START));
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(content), peg::ci(tool_calls), peg::ci(end)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!(rf || (tools && g.tool_choice == chat_render::ToolChoice.Required)));
        chat_render::add_trigger(chat_render::Trigger.Word, TOOL_CALL_START);
    }
}

//
// MiniCPM5 (minicpm5.cpp)
//

fn init_minicpm5(t: chat_render::Template, g: chat_render::Gen) {
    // the message delimiters
    chat_render::add_delim(chat_render::Role.Assistant, "<|im_start|>assistant");
    chat_render::add_delim(chat_render::Role.Tool, "<|im_start|>user\n<tool_response>");
    chat_render::add_delim(chat_render::Role.User, "<|im_start|>user");
    chat_render::add_delim(chat_render::Role.System, "<|im_start|>system");
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    preserve("<function");
    preserve("<param");
    preserve("</function>");
    preserve("</param>");
    preserve("<think>");
    preserve("</think>");
    chat_render::thinking_start.append("<think>");
    chat_render::list_push(chat_render::thinking_ends, "</think>");
    let tools = has_tools();
    let rf = has_response_format();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<|im_start|>assistant\n<think>\n");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append("\n</think>\n\n"); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let generation_prompt = peg::literal("<|im_start|>assistant\n");
    var reasoning = peg::eps();
    if extract {
        // ("<think>" << reasoning(until("</think>")) << "</think>") + space()
        let s = peg::space();
        let r = chat_peg::reasoning(peg::until("</think>"));
        let open = peg::literal("<think>");
        let a = peg::spaced(open, r);
        let close = peg::literal("</think>");
        let b = peg::spaced(a, close);
        reasoning = peg::seq2(b, s);
    }
    var root = -1;
    if rf {
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format", node, false));
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c)]);
    } else if tools && g.tool_choice != chat_render::ToolChoice.None {
        // CDATA, or up to </param>
        var a = -1;
        {
            let cl = chat_peg::tool_arg_close(peg::literal("</param>"));
            let sv = chat_peg::tool_arg_string_value(peg::until("]]>"));
            let th = peg::through_s(sv, "]]>");
            let l1 = peg::literal("<![CDATA[");
            a = peg::chain([peg::ci(l1), peg::ci(th), peg::ci(cl)]);
        }
        var b = -1;
        {
            let cl = chat_peg::tool_arg_close(peg::literal("</param>"));
            let sv = chat_peg::tool_arg_string_value(peg::until("</param>"));
            let th = peg::through(sv, cl);
            let n = peg::negate(peg::literal("<![CDATA["));
            b = peg::seq2(n, th);
        }
        let string_value = peg::choice([a, b]);
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            var arg_rules: i64[>..] = [];
            let root_node = chat_peg::params_schema(func);
            for k in json_schema::prop_count(root_node) {
                let pname = str(json_schema::prop_name(root_node, k));
                let pnode = json_schema::prop_node(root_node, k);
                var value_parser = peg::eps();
                if json_schema::may_be_string(pnode) {
                    value_parser = string_value;
                } else {
                    let cl = chat_peg::tool_arg_close(peg::literal("</param>"));
                    let j = peg::json();
                    let jv = chat_peg::tool_arg_json_value(peg::schema(j, str("tool-", i, "-arg-", k, "-schema"), pnode, false));
                    value_parser = peg::seq2(jv, cl);
                }
                // tool_arg(tool_arg_open("<param name=\"" + tool_arg_name(name) + "\">") + value)
                let l2 = peg::literal("\">");
                let tan = chat_peg::tool_arg_name(peg::literal(pname));
                let l1 = peg::literal("<param name=\"");
                let open = chat_peg::tool_arg_open(peg::chain([peg::ci(l1), peg::ci(tan), peg::ci(l2)]));
                arg_rules.push(chat_peg::tool_arg(peg::seq2(open, value_parser)));
            }
            var args = peg::eps();
            if arg_rules.len > 0 {
                let s = peg::space();
                args = peg::zero_or_more(peg::seq2(peg::choice(arg_rules), s));
            }
            // tool(tool_open("<function name=\"" + tool_name(name) + "\">") << tool_args(args) << tool_close("</function>"))
            let l2 = peg::literal("\">");
            let tn = chat_peg::tool_name(peg::literal(name));
            let l1 = peg::literal("<function name=\"");
            let open = chat_peg::tool_open(peg::chain([peg::ci(l1), peg::ci(tn), peg::ci(l2)]));
            let ta = chat_peg::tool_args(args);
            let x = peg::spaced(open, ta);
            let tc = chat_peg::tool_close(peg::literal("</function>"));
            let tp = chat_peg::tool(peg::spaced(x, tc));
            let r = peg::rule(str("tool-", i), tp, false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        let max_calls = if g.parallel_tool_calls { -1 } else { 1 };
        let s = peg::space();
        let tool_calls = peg::trigger_rule("tool-call", peg::repeat(peg::seq2(tool_choice, s), 1, max_calls));
        let content = chat_peg::content(peg::until("<function"));
        let e = peg::end();
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(content), peg::ci(tool_calls), peg::ci(e)]);
    } else {
        let e = peg::end();
        let c = chat_peg::content(peg::rest());
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c), peg::ci(e)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!(rf || (tools && g.tool_choice == chat_render::ToolChoice.Required)));
        chat_render::add_trigger(chat_render::Trigger.Word, "<function");
    }
}

//
// Qwen3-Coder, Qwen3.5, Nemotron Nano 3, StepFun 3.5 (qwen3-coder.cpp)
//

fn init_qwen3_coder(t: chat_render::Template, g: chat_render::Gen) {
    // the message delimiters (Qwen3-Coder, Qwen3.5, Nemotron Nano 3; StepFun-3.5-Flash's tool_response)
    chat_render::add_delim(chat_render::Role.Assistant, "<|im_start|>assistant");
    chat_render::add_delim(chat_render::Role.Tool, "<|im_start|>user\n<tool_response>");
    chat_render::add_delim(chat_render::Role.Tool, "<|im_start|>tool_response");
    chat_render::add_delim(chat_render::Role.Tool, "<|im_start|>tool\n");     // Qwen4
    chat_render::add_delim(chat_render::Role.User, "<|im_start|>user");
    let GEN_PREFIX = "<|im_start|>assistant\n";
    let supports_reasoning = find(chat_render::source(t), "<think>") >= 0;
    // compact reasoning: "<think>" + reasoning + "</think>" + content with no separators (Qwen4), unlike the
    // "<think>\n...\n</think>\n\n" of Qwen3.5; the template shows it when thinking is turned off
    var compact_think = false;
    if supports_reasoning {
        let probe = chat_render::Gen { messages: "[{\"role\":\"user\",\"content\":\"x\"}]", add_generation_prompt: true, enable_thinking: false, .. };
        var probe_gp: u8[>..] = [];
        fn probe_body() {
            chat_render::generation_prompt(t, probe, chat_render::Override { .. }, probe_gp);
            compact_think = ends_with(probe_gp, "<think></think>");
        }
        // a template that cannot render without thinking keeps the default layout
        exception::try<jinja::Fail>(probe_body);
    }
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = supports_reasoning;
    preserve("<tool_call>");
    preserve("</tool_call>");
    let is_qwen3_coder = !supports_reasoning;
    if supports_reasoning {
        chat_render::thinking_start.append("<think>");
        // both </think> and <tool_call> end the reasoning; the newline variant first, so the forced message has it
        if !compact_think { chat_render::list_push(chat_render::thinking_ends, "\n</think>"); }
        chat_render::list_push(chat_render::thinking_ends, "</think>");
        chat_render::list_push(chat_render::thinking_ends, "<tool_call>");
        preserve("<think>");
        preserve("</think>");
    }
    let tools = has_tools();
    let rf = has_response_format();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(GEN_PREFIX);
        if supports_reasoning {
            gp.append(if compact_think { "<think>" } else { "<think>\n" });
            gp.append(g.continue_reasoning);
            if g.continue_final_message == chat_render::Continue.Content { gp.append(if compact_think { "</think>" } else { "\n</think>\n\n" }); }
        }
        if g.continue_final_message == chat_render::Continue.Content { gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    peg::use_tokens = peg::n_tokens() > 0;     // build_chat_peg_parser(inputs.specials, ...)
    let generation_prompt = peg::literal(GEN_PREFIX);
    // the template strips the newline before </think>, so it stays out of the reasoning
    let te1 = peg::token("</think>");
    let te2 = peg::token("</think>");
    let ten = peg::literal("\n");
    let think_end = peg::choice2(peg::seq2(ten, te2), te1);
    let tb = peg::token("<tool_call>");
    let think_body = peg::until_p(peg::choice2(think_end, tb));
    let think_close = peg::choice2(think_end, peg::peek(peg::token("<tool_call>")));
    var reasoning_extracted = -1;
    {
        let r = chat_peg::reasoning(think_body);
        let s = peg::space();
        let tk = peg::token("<think>");
        reasoning_extracted = peg::optional(peg::chain([peg::ci(tk), peg::ci(s), peg::ci(r), peg::ci(think_close)]));
    }
    var reasoning_skipped = -1;
    {
        let s = peg::space();
        let tk = peg::token("<think>");
        reasoning_skipped = peg::optional(peg::chain([peg::ci(tk), peg::ci(s), peg::ci(think_body), peg::ci(think_close)]));
    }
    var reasoning = peg::eps();
    if supports_reasoning && extract { reasoning = reasoning_extracted; }
    var root = -1;
    if rf {
        // the answer must be bare JSON: the think block goes even when not extracted
        if supports_reasoning && !extract { reasoning = reasoning_skipped; }
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format", node, false));
        root = peg::seq2(generation_prompt, peg::spaced(reasoning, c));
    } else if tools && g.tool_choice != chat_render::ToolChoice.None {
        let arg_close = chat_peg::tool_arg_close(peg::literal("\n</parameter>\n"));
        // the model may write an empty string with a single "\n"
        var arg_lead = -1;
        {
            let e = peg::eps();
            let nl = peg::literal("\n");
            let close = peg::literal("\n</parameter>\n");
            let pk = peg::peek(close);
            arg_lead = peg::gbnf(peg::choice2(peg::choice2(pk, nl), e), "");
        }
        let sv = chat_peg::tool_arg_string_value(peg::until("\n</parameter>\n"));
        let th = peg::through(sv, arg_close);
        let arg_string = peg::rule("xml-arg-string", peg::seq2(arg_lead, th), false);
        let min_calls = if g.tool_choice == chat_render::ToolChoice.Required { 1 } else { 0 };
        let more = if g.parallel_tool_calls { peg::zero_or_more(peg::ref("tool-call")) } else { peg::eps() };
        var starts = peg::token("<tool_call>");
        var tool_calls = peg::choice([]);
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            guard chat_peg::tool_allowed(g.tool_choice == chat_render::ToolChoice.None, name) else { continue; }
            var required_args: i64[>..] = [];
            var optional_args: i64[>..] = [];
            let root_node = chat_peg::params_schema(func);
            for k in json_schema::prop_count(root_node) {
                let rule_name = str("tool-", i, "-arg-", k);
                let pname = str(json_schema::prop_name(root_node, k));
                let pnode = json_schema::prop_node(root_node, k);
                // tool_arg_open("<parameter=" + tool_arg_name(literal(name)) + ">")
                let tan = chat_peg::tool_arg_name(peg::literal(pname));
                let arg_open = chat_peg::tool_arg_open(peg::chain([peg::cs("<parameter="), peg::ci(tan), peg::cs(">")]));
                let types = json_schema::value_types(pnode);
                let string_bit = 1 << json_schema::TYPE_STRING;
                var arg_value = peg::eps();
                if (types & string_bit) == 0 {
                    let j = peg::json();
                    let jv = chat_peg::tool_arg_json_value(peg::schema(j, str(rule_name, "-schema"), pnode, false));
                    let nl = peg::literal("\n");
                    arg_value = peg::seq2(peg::seq2(nl, jv), arg_close);
                } else if types == string_bit {
                    arg_value = arg_string;
                } else {
                    // the string alternative takes any text, so the grammar keeps only it;
                    // the parser tries the JSON ones first, to type the value
                    var json_value = peg::choice([]);
                    if (types & (1 << json_schema::TYPE_OBJECT)) != 0 { json_value = peg::choice2(json_value, peg::json_object()); }
                    if (types & (1 << json_schema::TYPE_ARRAY)) != 0 { json_value = peg::choice2(json_value, peg::json_array()); }
                    if (types & ((1 << json_schema::TYPE_NUMBER) | (1 << json_schema::TYPE_INTEGER))) != 0 { json_value = peg::choice2(json_value, peg::json_number()); }
                    if (types & (1 << json_schema::TYPE_BOOLEAN)) != 0 { json_value = peg::choice2(json_value, peg::json_bool()); }
                    if (types & (1 << json_schema::TYPE_NULL)) != 0 { json_value = peg::choice2(json_value, peg::json_null()); }
                    let jv = chat_peg::tool_arg_json_value(json_value);
                    let nl = peg::literal("\n");
                    let at = peg::atomic(peg::seq2(peg::seq2(nl, jv), arg_close));
                    arg_value = peg::gbnf(peg::choice2(at, arg_string), "xml-arg-string");
                }
                let arg_rule = peg::rule(rule_name, chat_peg::tool_arg(peg::seq2(arg_open, arg_value)), false);
                if json_schema::prop_required(root_node, k) { required_args.push(arg_rule); } else { optional_args.push(arg_rule); }
            }
            // required arguments in any order: Qwen does not always keep it
            var args = chat_peg::permute(str("tool-", i, "-args"), required_args);
            if optional_args.len > 0 { args = peg::seq2(args, peg::zero_or_more(peg::choice(optional_args))); }
            // opener: tool_open("<function=" + tool_name(name) + ">")
            let tn = chat_peg::tool_name(peg::literal(name));
            let opener = chat_peg::tool_open(peg::chain([peg::cs("<function="), peg::ci(tn), peg::cs(">")]));
            // body: "\n" + tool_args(args) + tool_close("</function>\n")
            let tc = chat_peg::tool_close(peg::literal("</function>\n"));
            let ta = chat_peg::tool_args(args);
            let nl = peg::literal("\n");
            let body = peg::chain([peg::ci(nl), peg::ci(ta), peg::ci(tc)]);
            let r = peg::rule(str("tool-", i), chat_peg::tool(peg::seq2(opener, body)), false);
            tool_choice = peg::choice2(tool_choice, r);
            if is_qwen3_coder {
                // Qwen3-Coder models sometimes leave out <tool_call>: the whole <function=name>
                // opener is a trigger too (not <function alone, as #include <functional>)
                let s = peg::space();
                let et = peg::token("</tool_call>");
                let rest = peg::chain([peg::ci(body), peg::ci(et), peg::ci(s), peg::ci(more)]);
                let tr = peg::trigger_rule_sr(str("tool-calls-", i), opener, rest);
                tool_calls = peg::choice2(tool_calls, tr);
                starts = peg::choice2(starts, opener);
            }
        }
        let s = peg::space();
        let et = peg::token("</tool_call>");
        let tool_call_body = peg::chain([peg::ci(tool_choice), peg::ci(et), peg::ci(s)]);
        {
            let nl = peg::literal("\n");
            let st = peg::token("<tool_call>");
            peg::rule("tool-call", peg::chain([peg::ci(st), peg::ci(nl), peg::ci(tool_call_body)]), false);
        }
        {
            let nl = peg::literal("\n");
            let rest = peg::chain([peg::ci(nl), peg::ci(tool_call_body), peg::ci(more)]);
            let st = peg::token("<tool_call>");
            let tr = peg::trigger_rule_sr("tool-calls", st, rest);
            tool_calls = peg::choice2(tool_calls, tr);
        }
        // the templates separate content from the calls with one or two newlines: the content stops before them
        let b1 = peg::seq2(peg::literal("\n"), starts);
        let a1 = peg::seq2(peg::literal("\n\n"), starts);
        let content_end = peg::choice2(peg::choice2(a1, b1), starts);
        // a << b << c: C++17 makes the left operand of << first
        let c = chat_peg::content(peg::until_p(content_end));
        let rc = peg::spaced(reasoning, c);
        let rep = peg::repeat(tool_calls, min_calls, 1);
        root = peg::seq2(generation_prompt, peg::spaced(rc, rep));
    } else {
        let c = chat_peg::content(peg::rest());
        root = peg::seq2(generation_prompt, peg::spaced(reasoning, c));
    }
    chat_render::parser = peg::build(root);
    if include {
        // the grammar scans for the triggers itself, so the sampler runs it from the first token
        build_grammar_as(false, !rf && g.tool_choice == chat_render::ToolChoice.Auto);
    }
}

//
// Inkling 1 and 2 (inkling.cpp): the assistant turn is a list of blocks,
// each closed by <|end_message|>:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
// Not ported: the media markers moved out of the text blocks (no media here).
//

// tool_open("{") << json_member("name", "\"" + tool_name(json_name) + "\"") << ","
//   << json_member("args", tool_args(json())) << tool_close("}") + end
fn inkling_tool_body(json_name: i64, end: i64) -> i64 {
    let open = chat_peg::tool_open(peg::literal("{"));
    let q2 = peg::literal("\"");
    let tn = chat_peg::tool_name(json_name);
    let q1 = peg::literal("\"");
    let name_member = peg::json_member("name", peg::chain([peg::ci(q1), peg::ci(tn), peg::ci(q2)]));
    let a = peg::spaced(open, name_member);
    let b = peg::spaced(a, peg::literal(","));
    let args_member = peg::json_member("args", chat_peg::tool_args(peg::json()));
    let c = peg::spaced(b, args_member);
    let close = peg::seq2(chat_peg::tool_close(peg::literal("}")), end);
    return peg::spaced(c, close);
}

// The template makes one message block per content part, but a media
// marker comes inside the text of a message (inkling_split_media):
// <header><|content_text|>{media}text<|end_message|> -->
// <header>{media}<|end_message|><header><|content_text|>text<|end_message|>
fn inkling_split_media() {
    let TEXT = "<|content_text|>";
    let END = "<|end_message|>";
    let MEDIA_BEG = "<__media_";
    let MEDIA_END = "__>";
    var src_text: u8[>..] = [];
    src_text.append(chat_render::prompt);
    var src: chat_render::PromptPart[>..] = [];
    for p in chat_render::prompt_parts { src.push(p); }
    fn text_of(k: i64) -> const u8[:] { src_text[if k == 0 { 0 } else { src[k - 1].end }..src[k].end] }
    fn is_media(k: i64) -> bool { (src[k].mark & chat_render::MARK_MEDIA) != 0 }
    var out_text: u8[>..] = [];
    var out_end: i64[>..] = [];
    var out_mark: u32[>..] = [];
    fn push(text: const u8[:], mark: u32) { out_text.append(text); out_end.push(out_text.len); out_mark.push(mark); }
    fn last_text() -> const u8[:] {
        let n = out_end.len;
        return out_text[if n > 1 { out_end[n - 2] } else { 0 }..out_end[n - 1]];
    }
    var i = 0;
    while i < src.len {
        // the text block is a run of input parts [i, j), with at least one media part
        var j = i;
        var has_media = false;
        while j < src.len && src[j].mark != 0 { has_media = has_media || is_media(j); j++; }
        let in_text_block = has_media && out_end.len > 0 && out_mark[out_mark.len - 1] == 0 && ends_with(last_text(), TEXT) &&
            j < src.len && starts_with(text_of(j), END);
        let header_pos = if in_text_block { rfind(last_text(), "<|message_") } else { -1 };
        if header_pos < 0 {
            push(text_of(i), src[i].mark);
            i++;
            continue;
        }
        var header: u8[>..] = [];
        header.append(last_text()[header_pos..last_text().len - TEXT.len]);
        // one segment per marker, neighbour markers are merged into one media part
        var seg_at: i64[>..] = [];
        var seg_len: i64[>..] = [];
        var seg_mark: u32[>..] = [];
        for k in i..j {
            let start = if k == 0 { 0 } else { src[k - 1].end };
            let text = text_of(k);
            if !is_media(k) {
                if text.len > 0 { seg_at.push(start); seg_len.push(text.len); seg_mark.push(src[k].mark); }
                continue;
            }
            var at = 0;
            while at < text.len {
                let rest = text[at..];
                let end = find(rest, MEDIA_END);
                let len = if starts_with(rest, MEDIA_BEG) && end >= 0 { end + MEDIA_END.len } else { rest.len };
                seg_at.push(start + at);
                seg_len.push(len);
                seg_mark.push(src[k].mark);
                at += len;
            }
        }
        var prev_text = false;
        for k in seg_at.len {
            let media = (seg_mark[k] & chat_render::MARK_MEDIA) != 0;
            if k > 0 && (media || !prev_text) {
                push(str(END, header, if media { "" } else { TEXT }), 0);
            } else if k == 0 && media {
                // mtmd opens the media block
                out_text.resize(out_text.len - TEXT.len);
                out_end[out_end.len - 1] = out_text.len;
            }
            push(src_text[seg_at[k]..seg_at[k] + seg_len[k]], seg_mark[k]);
            prev_text = !media;
        }
        i = j;
    }
    chat_render::prompt.clear();
    chat_render::prompt.append(out_text);
    chat_render::prompt_parts.clear();
    for k in out_end.len { chat_render::prompt_parts.push(chat_render::PromptPart { end: out_end[k], mark: out_mark[k] }); }
}

fn init_inkling(t: chat_render::Template, g: chat_render::Gen) {
    let HEADER = "<|message_model|>";
    let THINK = "<|content_thinking|>";
    let TEXT = "<|content_text|>";
    let TOOL_JSON = "<|content_invoke_tool_json|>";
    let END = "<|end_message|>";
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    inkling_split_media();
    for tk in [HEADER, THINK, TEXT, TOOL_JSON, END] { preserve(tk); }
    chat_render::thinking_start.append(THINK);
    chat_render::list_push(chat_render::thinking_ends, END);
    chat_render::add_delim(chat_render::Role.Assistant, HEADER);
    chat_render::add_delim(chat_render::Role.User, "<|message_user|>");
    chat_render::add_delim(chat_render::Role.System, "<|message_system|>");
    chat_render::add_delim(chat_render::Role.Tool, "<|message_tool|>");
    if chat_render::has_continuation(g) {
        gp.clear();
        if g.continue_reasoning.len > 0 {
            gp.append(HEADER);
            gp.append(THINK);
            gp.append(g.continue_reasoning);
        }
        if g.continue_final_message == chat_render::Continue.Content {
            if gp.len > 0 { gp.append(END); }
            gp.append(HEADER);
            gp.append(TEXT);
            gp.append(g.continue_content);
        }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let use_tools = tools && g.tool_choice != chat_render::ToolChoice.None;
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    peg::begin();
    peg::use_tokens = peg::n_tokens() > 0;     // build_chat_peg_parser(inputs.specials, ...)
    let header = peg::token(HEADER);
    let end = peg::token(END);
    let think = peg::token(THINK);
    var thinking = -1;
    if extract {
        let r = chat_peg::reasoning(peg::until_p(end));
        thinking = peg::rule("thinking", peg::chain([peg::ci(think), peg::ci(r), peg::ci(end)]), false);
    } else {
        let b = chat_peg::content(peg::seq2(peg::until_p(end), end));
        let a = peg::atomic(chat_peg::content(think));
        thinking = peg::rule("thinking", peg::seq2(a, b), false);
    }
    var text = -1;
    {
        let c = chat_peg::content(peg::until_p(end));
        let tt = peg::token(TEXT);
        text = peg::rule("text", peg::chain([peg::ci(tt), peg::ci(c), peg::ci(end)]), false);
    }
    var root = -1;
    if rf {
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let response_format = peg::rule("response-format", chat_peg::content(peg::schema(j, "response-format-schema", node, false)), false);
        let tt = peg::token(TEXT);
        let z = peg::zero_or_more(peg::seq2(header, thinking));
        root = peg::chain([peg::ci(z), peg::ci(header), peg::ci(tt), peg::ci(response_format), peg::ci(end)]);
    } else {
        let blocks = peg::zero_or_more(peg::seq2(header, peg::choice2(thinking, text)));
        if !use_tools {
            root = blocks;
        } else if g.tool_choice == chat_render::ToolChoice.Required {
            let tool_json = peg::token(TOOL_JSON);
            var tool_choice = peg::choice([]);
            for i in json_schema::json_len(tools_v) {
                let func = function_of(i);
                guard func >= 0 else { continue; }
                let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
                var quoted: u8[>..] = [];
                json_schema::json_string(quoted, name);
                // the research model writes no name before the tool call token
                let json_name = peg::literal(quoted[1..quoted.len - 1]);
                let body = inkling_tool_body(json_name, end);
                let on = peg::optional(peg::literal(name));
                let r = peg::rule(str("tool-", i), chat_peg::tool(peg::chain([peg::ci(on), peg::ci(tool_json), peg::ci(body)])), false);
                tool_choice = peg::choice2(tool_choice, r);
            }
            var calls = tool_choice;
            if g.parallel_tool_calls {
                let z = peg::zero_or_more(peg::seq2(header, tool_choice));
                calls = peg::seq2(tool_choice, z);
            }
            root = peg::chain([peg::ci(blocks), peg::ci(header), peg::ci(calls)]);
        } else {
            let tool_json = peg::token(TOOL_JSON);
            let name = peg::until_p(tool_json);
            let body = inkling_tool_body(peg::string_content('"'), end);
            let tp = chat_peg::tool(peg::chain([peg::ci(name), peg::ci(tool_json), peg::ci(body)]));
            let next = peg::rule("tool-call", peg::seq2(header, tp), false);
            let more = if g.parallel_tool_calls { peg::zero_or_more(next) } else { peg::eps() };
            let tr = peg::trigger_rule_sr("tool-calls", tool_json, peg::seq2(body, more));
            let calls = peg::chain([peg::ci(header), peg::ci(name), peg::ci(tr)]);
            root = peg::seq2(blocks, peg::optional(calls));
        }
    }
    chat_render::parser = peg::build(root);
    if rf || use_tools {
        build_grammar_as(false, !rf && g.tool_choice == chat_render::ToolChoice.Auto);
    }
}

//
// Olala (olala.cpp): an assistant turn is a sequence of channels, each
// "<|channel_start|>{name}<|content|>{text}<|channel_end|>": analysis
// (reasoning), final (answer), then tools when the model calls some:
// <toolcalls><call id="{id}"><name>{name}</name><arguments>{json}</arguments></call>...</toolcalls>
// The generation prompt opens the analysis channel, and closes it right
// away when reasoning is disabled.
//

fn init_olala(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append("<|channel_start|>analysis<|content|>");
    chat_render::list_push(chat_render::thinking_ends, "<|channel_end|>");
    for tk in ["<|im_start|>", "<|im_end|>", "<|channel_start|>", "<|channel_end|>", "<|content|>"] { preserve(tk); }
    chat_render::add_delim(chat_render::Role.Assistant, "<|im_start|>assistant");
    chat_render::add_delim(chat_render::Role.User, "<|im_start|>user");
    chat_render::add_delim(chat_render::Role.System, "<|im_start|>system");
    chat_render::add_delim(chat_render::Role.System, "<|im_start|>developer");
    chat_render::add_delim(chat_render::Role.Tool, "<|im_start|>tool");
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<|im_start|>assistant<|channel_start|>analysis<|content|>");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content {
            gp.append("<|channel_end|><|channel_start|>final<|content|>");
            gp.append(g.continue_content);
        }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let tools = has_tools();
    // any JSON object, even empty, is a response format here
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    peg::begin();
    peg::use_tokens = peg::n_tokens() > 0;     // build_chat_peg_parser(inputs.specials, ...)
    let channel_start = peg::token("<|channel_start|>");
    let channel_end = peg::token("<|channel_end|>");
    let open_content = peg::token("<|content|>");
    var start = -1;
    {
        let a = peg::literal("assistant");
        let im = peg::token("<|im_start|>");
        start = peg::seq2(im, a);
    }
    let text = peg::until_p(peg::token("<|channel_end|>"));
    fn open(name: const u8[:]) -> i64 {
        let l = peg::literal(name);
        return peg::seq2(peg::seq2(channel_start, l), open_content);
    }
    var root = -1;
    if rf {
        // the answer must be bare JSON: the analysis channel goes even when not extracted
        let reasoning = if extract { chat_peg::reasoning(text) } else { text };
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let response = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let fin = open("final");
        let rule = peg::rule("response-format", peg::seq2(peg::seq2(fin, response), channel_end), false);
        let an = open("analysis");
        root = peg::chain([peg::ci(start), peg::ci(an), peg::ci(reasoning), peg::ci(channel_end), peg::ci(rule)]);
    } else {
        // without extraction the analysis channel stays in the content with its markers
        var analysis = -1;
        if extract {
            let rs = chat_peg::reasoning(text);
            let an = open("analysis");
            analysis = peg::rule("analysis", peg::seq2(peg::seq2(an, rs), channel_end), false);
        } else {
            let an = open("analysis");
            analysis = peg::rule("analysis", chat_peg::content(peg::seq2(peg::seq2(an, text), channel_end)), false);
        }
        var final_msg = -1;
        {
            let c = chat_peg::content(text);
            let fin = open("final");
            final_msg = peg::rule("final", peg::seq2(peg::seq2(fin, c), channel_end), false);
        }
        if tools && g.tool_choice != chat_render::ToolChoice.None {
            var tool_choice = peg::choice([]);
            for i in json_schema::json_len(tools_v) {
                let func = function_of(i);
                guard func >= 0 else { continue; }
                let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
                // tool_close(literal("</arguments>") + space() + literal("</call>"))
                var close = -1;
                {
                    let c = peg::literal("</call>");
                    let sp = peg::space();
                    let a = peg::literal("</arguments>");
                    close = chat_peg::tool_close(peg::seq2(peg::seq2(a, sp), c));
                }
                let args = chat_peg::tool_args_schema(i, func);
                // tool_open("<call id=\"" + tool_id(until("\"")) + "\">" + space() + "<name>" + tool_name(name) + "</name>" + space() + "<arguments>"), the literals all explicit
                var open_call = -1;
                {
                    let t9 = peg::literal("<arguments>");
                    let t8 = peg::space();
                    let t7 = peg::literal("</name>");
                    let t6 = chat_peg::tool_name(peg::literal(name));
                    let t5 = peg::literal("<name>");
                    let t4 = peg::space();
                    let t3 = peg::literal("\">");
                    let t2 = chat_peg::tool_id(peg::until("\""));
                    let t1 = peg::literal("<call id=\"");
                    open_call = chat_peg::tool_open(peg::chain([peg::ci(t1), peg::ci(t2), peg::ci(t3), peg::ci(t4), peg::ci(t5), peg::ci(t6), peg::ci(t7), peg::ci(t8), peg::ci(t9)]));
                }
                let rl = peg::rule(str("tool-", i), chat_peg::tool(peg::seq2(peg::seq2(open_call, args), close)), false);
                tool_choice = peg::choice2(tool_choice, rl);
            }
            // the tools channel opener is the trigger, tool markup written in the answer stays content
            let min_calls = if g.tool_choice == chat_render::ToolChoice.Required { 1 } else { 0 };
            let max_calls = if g.parallel_tool_calls { -1 } else { 1 };
            var calls = -1;
            {
                let s6 = peg::space();
                let s5 = peg::literal("</toolcalls>");
                let sp = peg::space();
                let s4 = peg::repeat(peg::seq2(tool_choice, sp), min_calls, max_calls);
                let s3 = peg::space();
                let s2 = peg::literal("<toolcalls>");
                let s1 = peg::space();
                let rest = peg::chain([peg::ci(s1), peg::ci(s2), peg::ci(s3), peg::ci(s4), peg::ci(s5), peg::ci(s6), peg::ci(channel_end)]);
                let ot = open("tools");
                calls = peg::trigger_rule_sr("tools", ot, rest);
            }
            if g.tool_choice == chat_render::ToolChoice.Required {
                let of = peg::optional(final_msg);
                root = peg::chain([peg::ci(start), peg::ci(analysis), peg::ci(of), peg::ci(calls)]);
            } else {
                let ot = peg::optional(calls);
                let alt = peg::choice2(calls, peg::seq2(final_msg, ot));
                root = peg::seq2(peg::seq2(start, analysis), alt);
            }
        } else {
            root = peg::chain([peg::ci(start), peg::ci(analysis), peg::ci(final_msg)]);
        }
    }
    chat_render::parser = peg::build(root);
    if include {
        // the grammar scans for the trigger itself, so the sampler runs it from the first token
        build_grammar_as(false, !rf && g.tool_choice == chat_render::ToolChoice.Auto);
    }
}

//
// Apertus 1.5 (apertus.cpp): reasoning <|inner_prefix|>{reasoning}<|inner_suffix|>,
// tool calls <|tools_prefix|>[{"function_name": { ... }}]<|tools_suffix|>
//

// The assistant messages' history as content.blocks: the template rejects
// mixed string and block formats (apertus_1_5_adjust_messages).
fn apertus_1_5_messages(g: chat_render::Gen, out: u8[>..]&) {
    var ok = false;
    fn adjust() {
        jinja::reset();
        let arr = jinja::from_json(g.messages, 0);
        let res = jinja::mk_array();
        for i in jinja::arr_len(arr) {
            let m = jinja::arr_at(arr, i);
            if role_of(m) != "assistant" { jinja::arr_push(res, m); continue; }
            let blocks = jinja::mk_array();
            fn add_block(ty: const u8[:], key: const u8[:], v: i64) {
                let b = jinja::mk_object();
                jinja::obj_set_name(b, "type", jinja::mk_str(ty, 0));
                jinja::obj_set_name(b, key, v);
                jinja::arr_push(blocks, b);
            }
            let rc = jinja::obj_get_name(m, "reasoning_content");
            if rc >= 0 && jinja::kind(rc) == jinja::ValKind.String && jinja::sbytes(rc).len > 0 { add_block("thoughts", "text", rc); }
            let ct = jinja::obj_get_name(m, "content");
            if ct >= 0 && jinja::kind(ct) == jinja::ValKind.String && jinja::sbytes(ct).len > 0 { add_block("response", "text", ct); }
            if has_tool_calls(m) { add_block("tool_calls", "calls", jinja::obj_get_name(m, "tool_calls")); }
            let content = jinja::mk_object();
            jinja::obj_set_name(content, "blocks", blocks);
            // converted["content"] = ..., then reasoning_content and tool_calls erased
            let converted = jinja::mk_object();
            var has_content = false;
            for k in jinja::obj_len(m) {
                let key = jinja::sbytes(jinja::obj_key(m, k));
                if key == "content" { jinja::obj_set_name(converted, key, content); has_content = true; }
                else if key != "reasoning_content" && key != "tool_calls" { jinja::obj_set_name(converted, key, jinja::obj_value(m, k)); }
            }
            if !has_content { jinja::obj_set_name(converted, "content", content); }
            jinja::arr_push(res, converted);
        }
        chat_render::dump(out, res);
        ok = true;
    }
    exception::try<jinja::Fail>(adjust);
    if !ok { fail_render(); }
}

fn init_apertus_1_5(t: chat_render::Template, g: chat_render::Gen) {
    let ASSISTANT_START = "<|assistant_start|>";
    let INNER_START = "<|inner_prefix|>";
    let INNER_END = "<|inner_suffix|>";
    let TOOLS_START = "<|tools_prefix|>";
    let TOOLS_END = "<|tools_suffix|>";
    var adjusted: u8[>..] = [];
    apertus_1_5_messages(g, adjusted);
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { has_messages: true, messages: adjusted, .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append(INNER_START);
    chat_render::list_push(chat_render::thinking_ends, INNER_END);
    for tk in [INNER_START, INNER_END, TOOLS_START, TOOLS_END] { preserve(tk); }
    chat_render::add_delim(chat_render::Role.Assistant, ASSISTANT_START);
    chat_render::add_delim(chat_render::Role.Tool, "<|tool_output_start|>");
    chat_render::add_delim(chat_render::Role.User, "<|user_start|>");
    chat_render::add_delim(chat_render::Role.System, "<|system_start|>");
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(ASSISTANT_START);
        if g.continue_reasoning.len > 0 {
            gp.append(INNER_START);
            gp.append(g.continue_reasoning);
            if g.continue_final_message == chat_render::Continue.Content { gp.append(INNER_END); }
        }
        if g.continue_final_message == chat_render::Continue.Content { gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let tools = has_tools() && g.tool_choice != chat_render::ToolChoice.None;
    let rf = has_response_format();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || tools;
    peg::begin();
    let generation_prompt = peg::literal(ASSISTANT_START);
    let end = peg::end();
    var reasoning = peg::eps();
    if extract {
        let ie = peg::literal(INNER_END);
        let r = chat_peg::reasoning(peg::until(INNER_END));
        let is = peg::literal(INNER_START);
        reasoning = peg::optional(peg::seq2(peg::seq2(is, r), ie));
    }
    var root = -1;
    if rf {
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c), peg::ci(end)]);
    } else if !tools {
        let c = chat_peg::content(peg::rest());
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c), peg::ci(end)]);
    } else {
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            // no prefix of the name emitted before the whole JSON key is there
            var key = -1;
            {
                let k7 = peg::literal(":");
                let k6 = peg::space();
                let k5 = peg::literal("\"");
                let k4 = chat_peg::tool_name(peg::literal(name));
                let k3 = peg::literal("\"");
                let k2 = peg::space();
                let k1 = chat_peg::tool_open(peg::literal("{"));
                key = peg::atomic(peg::chain([peg::ci(k1), peg::ci(k2), peg::ci(k3), peg::ci(k4), peg::ci(k5), peg::ci(k6), peg::ci(k7)]));
            }
            let tc = chat_peg::tool_close(peg::literal("}"));
            let s2 = peg::space();
            let j = peg::json();
            let node = chat_peg::params_schema(func);
            let ta = chat_peg::tool_args(peg::schema(j, str("tool-", name, "-schema"), node, false));
            let s1 = peg::space();
            let body = peg::chain([peg::ci(key), peg::ci(s1), peg::ci(ta), peg::ci(s2), peg::ci(tc)]);
            tool_choice = peg::choice2(tool_choice, peg::rule(str("tool-", name), chat_peg::tool(body), false));
        }
        var tool_calls = tool_choice;
        if g.parallel_tool_calls {
            let sb = peg::space();
            let comma = peg::literal(",");
            let sa = peg::space();
            let more = peg::zero_or_more(peg::chain([peg::ci(sa), peg::ci(comma), peg::ci(sb), peg::ci(tool_choice)]));
            tool_calls = peg::seq2(tool_calls, more);
        }
        // the EOG token is allowed once the tool call JSON is complete
        let suffix = peg::optional(peg::literal(TOOLS_END));
        var tool_section = -1;
        {
            let u8_ = peg::space();
            let u7 = peg::literal("]");
            let u6 = peg::space();
            let u4 = peg::space();
            let u3 = peg::literal("[");
            let u2 = peg::space();
            let u1 = peg::literal(TOOLS_START);
            tool_section = peg::trigger_rule("tool-call", peg::chain([peg::ci(u1), peg::ci(u2), peg::ci(u3), peg::ci(u4), peg::ci(tool_calls), peg::ci(u6), peg::ci(u7), peg::ci(u8_), peg::ci(suffix)]));
        }
        let content_before = chat_peg::content(peg::until(TOOLS_START));
        let content_after = chat_peg::content(peg::rest());
        let calls = if g.tool_choice == chat_render::ToolChoice.Required { tool_section } else { peg::optional(tool_section) };
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(content_before), peg::ci(calls), peg::ci(content_after), peg::ci(end)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        let lazy = !(rf || g.tool_choice == chat_render::ToolChoice.Required);
        build_grammar(lazy);
        if tools && lazy { chat_render::add_trigger(chat_render::Trigger.Word, TOOLS_START); }
    }
}

//
// dispatch
//

fn init_handler(t: chat_render::Template, g: chat_render::Gen) {
    tools_v = if g.tools.len > 0 { json_schema::json_value(g.tools) } else { -1 };
    schema_v = if g.json_schema.len > 0 { json_schema::json_value(g.json_schema) } else { -1 };
    let h = t.handler;
    match h {
        Lfm2 => {
            init_lfm2(t, g, true); return;
        },
        Lfm2_5 => {
            init_lfm2(t, g, false); return;
        },
        Minicpm5 => {
            init_minicpm5(t, g); return;
        },
        Qwen3Coder => {
            init_qwen3_coder(t, g); return;
        },
        Gemma4 => {
            init_gemma4(t, g); return;
        },
        Inkling => {
            init_inkling(t, g); return;
        },
        TranslateGemma => {
            init_translate_gemma(t, g); return;
        },
        GigachatV3 => {
            init_gigachat_v3(t, g); return;
        },
        FunctionaryV3_2 => {
            init_functionary_v3_2(t, g); return;
        },
        Cohere2moe => {
            init_cohere2moe(t, g); return;
        },
        KimiK2 => {
            init_kimi_k2(t, g); return;
        },
        KimiK3 => {
            init_kimi_k3(t, g); return;
        },
        Ministral3 => {
            init_ministral_3(t, g); return;
        },
        GptOss => {
            init_gpt_oss(t, g); return;
        },
        LlmJpHarmony => {
            init_llm_jp_harmony(t, g); return;
        },
        DeepseekV3_2 => {
            init_deepseek_v3_2(t, g); return;
        },
        Ling3 => {
            init_ling3(t, g); return;
        },
        K2Horizon => {
            init_k2_horizon(t, g); return;
        },
        MinimaxM3 => {
            init_minimax_m3(t, g); return;
        },
        MuseGlimmer => {
            init_muse_glimmer(t, g); return;
        },
        MuseSpark => {
            init_muse_spark(t, g); return;
        },
        HarmonyXml => {
            init_harmony_xml(t, g); return;
        },
        Apertus1_5 => {
            init_apertus_1_5(t, g); return;
        },
        Olala => {
            init_olala(t, g); return;
        },
        _ => {},
    }
    json_schema::fail(str("the dedicated handler ", handler_name(h), " is not ported yet"));
}

// The handler's params for template t with the inputs g, into chat_render
// (whose params the caller has cleared); false, and the message in err, if
// it fails.
fn try_init(t: chat_render::Template, g: chat_render::Gen) -> bool {
    var ok = false;
    err_jinja = false;
    fn body() { init_handler(t, g); ok = true; }
    exception::try<json_schema::Fail>(body) { f => err.clear(); err.append(json_schema::err); };
    return ok;
}

fn has_tool_calls(m: i64) -> bool {
    let tc = jinja::obj_get_name(m, "tool_calls");
    return tc >= 0 && jinja::kind(tc) == jinja::ValKind.Array && jinja::arr_len(tc) > 0;
}

fn role_of(m: i64) -> const u8[:] {
    let r = jinja::obj_get_name(m, "role");
    return if r >= 0 && jinja::kind(r) == jinja::ValKind.String { jinja::sbytes(r) } else { "" };
}

//
// Gemma 4 (gemma4.cpp)
//

// The tags of the Gemma 4 argument syntax, which the mapper reads; the
// rules may wrap them freely (common_chat_peg_gemma4_mapper).
let G4_STRING = "gemma4-string";
let G4_STRING_CONTENT = "gemma4-string-content";
let G4_NUMBER = "gemma4-number";
let G4_BOOL = "gemma4-bool";
let G4_NULL = "gemma4-null";
let G4_ARRAY = "gemma4-array";
let G4_DICT = "gemma4-dict";
let G4_DICT_KV = "gemma4-dict-kv";
let G4_DICT_KEY = "gemma4-dict-key";
let G4_DICT_KEY_NAME = "gemma4-dict-key-name";

// The rules of Gemma 4's values (gemma4_value_rules).
fn gemma4_value_rules() {
    let string_delim = peg::token("<|\"|>");
    {
        let sc = peg::tag(G4_STRING_CONTENT, peg::until_p(string_delim));
        peg::rule("gemma4-string", peg::tag(G4_STRING, peg::chain([peg::ci(string_delim), peg::ci(sc), peg::ci(string_delim)])), false);
    }
    peg::rule("gemma4-bool", peg::tag(G4_BOOL, peg::json_bool()), false);
    peg::rule("gemma4-null", peg::tag(G4_NULL, peg::json_null()), false);
    peg::rule("gemma4-number", peg::tag(G4_NUMBER, peg::json_number()), false);
    // keys are bare in the template, but Gemma 4 sometimes quotes them
    {
        let colon = peg::literal(":");
        let an = peg::tag(G4_DICT_KEY_NAME, peg::until_p(string_delim));
        let a = peg::chain([peg::ci(string_delim), peg::ci(an), peg::ci(string_delim)]);
        let b3 = peg::literal("\"");
        let bn = peg::tag(G4_DICT_KEY_NAME, peg::chars("[^\"]", 1, -1));
        let b1 = peg::literal("\"");
        let b = peg::chain([peg::ci(b1), peg::ci(bn), peg::ci(b3)]);
        let c3 = peg::literal("'");
        let cn = peg::tag(G4_DICT_KEY_NAME, peg::chars("[^']", 1, -1));
        let c1 = peg::literal("'");
        let c = peg::chain([peg::ci(c1), peg::ci(cn), peg::ci(c3)]);
        let d = peg::tag(G4_DICT_KEY_NAME, peg::chars("[^:}]", 1, -1));
        let ch = peg::choice([a, b, c, d]);
        peg::rule("gemma4-dict-key", peg::tag(G4_DICT_KEY, peg::seq2(ch, colon)), false);
    }
    {
        let v = peg::ref("gemma4-value");
        let s = peg::space();
        let k = peg::ref("gemma4-dict-key");
        peg::rule("gemma4-dict-kv", peg::tag(G4_DICT_KV, peg::chain([peg::ci(k), peg::ci(s), peg::ci(v)])), false);
    }
    if peg::rule_open("gemma4-dict", false) < 0 {
        let ws = peg::space();
        let member = peg::ref("gemma4-dict-kv");
        let comma = peg::literal(",");
        let members = peg::seq([member, peg::zero_or_more(peg::seq([comma, ws, member]))]);
        let open = peg::literal("{");
        let close1 = peg::literal("}");
        let close2 = peg::literal("}");
        peg::rule_close("gemma4-dict", peg::tag(G4_DICT, peg::seq([open, ws, peg::choice([close1, peg::seq([members, ws, close2])])])), false);
    }
    if peg::rule_open("gemma4-array", false) < 0 {
        let ws = peg::space();
        let value = peg::ref("gemma4-value");
        let comma = peg::literal(",");
        let elements = peg::seq([value, peg::zero_or_more(peg::seq([comma, ws, value]))]);
        let open = peg::literal("[");
        let close1 = peg::literal("]");
        let close2 = peg::literal("]");
        peg::rule_close("gemma4-array", peg::tag(G4_ARRAY, peg::seq([open, ws, peg::choice([close1, peg::seq([elements, ws, close2])])])), false);
    }
    if peg::rule_open("gemma4-value", false) < 0 {
        let a = peg::ref("gemma4-string");
        let b = peg::ref("gemma4-dict");
        let c = peg::ref("gemma4-array");
        let d = peg::ref("gemma4-number");
        let e = peg::ref("gemma4-bool");
        let f = peg::ref("gemma4-null");
        peg::rule_close("gemma4-value", peg::choice([a, b, c, d, e, f]), false);
    }
}

//
// gemma4_schema_parser: a parser of a tool's arguments in the shape of its
// parameter schema (Gemma 4's delimiters keep json-schema-to-grammar out).
// Rule names are kept in g4_text, a run per visit, and passed by place.
//

var g4_text: u8[>..<] = [];
var g4_props: i64[>..<] = [];
var g4_depth = 0;
// the $ref targets met, and the rule each got
var g4_ref_targets: i64[>..<] = [];
var g4_ref_text: u8[>..<] = [];
var g4_ref_at: i64[>..<] = [];

fn g4_name(at: i64, len: i64) -> const u8[:] { g4_text[at..at + len] }

// A name made from the one at (at, len) and a suffix, at the top of g4_text.
fn g4_child_name(at: i64, len: i64, suffix: const u8[:]) -> i64, i64 {
    let at0 = g4_text.len;
    for i in len { g4_text.push(g4_text[at + i]); }
    g4_text.append(suffix);
    return at0, g4_text.len - at0;
}

// Whether a schema has a shape of its own, rather than taking any value.
recursive fn g4_shaped(node: i64) -> bool {
    let nd = json_schema::nodes[node];
    let k = nd.kind;
    match k {
        Ref => {
            return nd.target >= 0;
        },
        AnyOf => {
            for i in nd.kids_n { if g4_shaped(json_schema::kids[nd.kids_at + i]) { return true; } }
            return false;
        },
        AllOf => {
            return nd.kids_n == 1 && g4_shaped(json_schema::kids[nd.kids_at]);
        },
        _ => {},
    }
    return k == json_schema::Kind.Array || k == json_schema::Kind.Tuple || k == json_schema::Kind.Object;
}

fn g4_key_name(key: const u8[:]) -> i64 { peg::tag(G4_DICT_KEY_NAME, peg::literal(key)) }

// A key: bare as the template writes it for an identifier, else quoted with
// either quote or the string delimiter, as models do.
fn g4_key(key: const u8[:]) -> i64 {
    var identifier = key.len > 0 && !(key[0] >= '0' && key[0] <= '9');
    for c in key {
        let alnum = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if !alnum && c != '_' { identifier = false; }
    }
    if identifier {
        let colon = peg::literal(":");
        return peg::tag(G4_DICT_KEY, peg::seq2(g4_key_name(key), colon));
    }
    var alts = peg::choice([]);
    if key.len > 0 && find(key, ":") < 0 && find(key, "}") < 0 && key[0] != '\'' && key[0] != '"' && key[0] != '<' {
        // unambiguous bare
        alts = peg::choice2(alts, g4_key_name(key));
    }
    {
        let e = peg::token("<|\"|>");
        let n = g4_key_name(key);
        let s = peg::token("<|\"|>");
        alts = peg::choice2(alts, peg::chain([peg::ci(s), peg::ci(n), peg::ci(e)]));
    }
    if find(key, "'") < 0 {
        let e = peg::literal("'");
        let n = g4_key_name(key);
        let s = peg::literal("'");
        alts = peg::choice2(alts, peg::chain([peg::ci(s), peg::ci(n), peg::ci(e)]));
    }
    if find(key, "\"") < 0 {
        let e = peg::literal("\"");
        let n = g4_key_name(key);
        let s = peg::literal("\"");
        alts = peg::choice2(alts, peg::chain([peg::ci(s), peg::ci(n), peg::ci(e)]));
    }
    let colon = peg::literal(":");
    return peg::tag(G4_DICT_KEY, peg::seq2(alts, colon));
}

recursive fn g4_visit(node: i64, at: i64, len: i64) -> i64 {
    g4_depth++;
    if g4_depth > json_schema::LIMIT {
        json_schema::fail(str("JSON schema is nested more than ", json_schema::LIMIT, " levels deep"));
    }
    let k = json_schema::nodes[node].kind;
    var r = -1;
    if k == json_schema::Kind.Ref { r = g4_visit_ref(node); }
    else if k == json_schema::Kind.AnyOf { r = g4_visit_any_of(node, at, len); }
    else if k == json_schema::Kind.AllOf {
        let nd = json_schema::nodes[node];
        r = if nd.kids_n == 1 { g4_visit(json_schema::kids[nd.kids_at], at, len) } else { peg::ref("gemma4-value") };
    }
    else if k == json_schema::Kind.Array { r = g4_visit_array(node, at, len); }
    else if k == json_schema::Kind.Tuple { r = g4_visit_tuple(node, at, len); }
    else if k == json_schema::Kind.Object { r = g4_visit_object(node, at, len); }
    else { r = peg::ref("gemma4-value"); }
    g4_depth--;
    return r;
}

// A $ref target reached from several places gets one rule, named by the
// order it was first seen in.
recursive fn g4_visit_ref(node: i64) -> i64 {
    let target = json_schema::nodes[node].target;
    if target < 0 { return peg::ref("gemma4-value"); }
    for tg, i in g4_ref_targets {
        if tg == target { return peg::ref(g4_ref_text[g4_ref_at[i]..g4_ref_at[i + 1]]); }
    }
    // root + "-ref-" + count: the root's name is the first run of g4_text
    let n = g4_ref_targets.len;
    g4_ref_targets.push(target);
    let rat = g4_ref_text.len;
    for i in g4_root_len { g4_ref_text.push(g4_text[i]); }
    g4_ref_text.append(str("-ref-", n));
    if g4_ref_at.len == 0 { g4_ref_at.push(0); }
    g4_ref_at.push(g4_ref_text.len);
    let rlen = g4_ref_text.len - rat;
    if peg::rule_open(g4_ref_text[rat..rat + rlen], false) >= 0 { return peg::ref(g4_ref_text[rat..rat + rlen]); }
    let vat = g4_text.len;
    for i in rlen { g4_text.push(g4_ref_text[rat + i]); }
    g4_text.append("-value");
    let p = g4_visit(target, vat, g4_text.len - vat);
    g4_text.resize(vat);
    return peg::rule_close(g4_ref_text[rat..rat + rlen], p, false);
}

var g4_root_len = 0;

// Shaped alternatives first, then any other one as a generic value.
recursive fn g4_visit_any_of(node: i64, at: i64, len: i64) -> i64 {
    if !g4_shaped(node) { return peg::ref("gemma4-value"); }
    let nd = json_schema::nodes[node];
    if nd.kids_n == 1 { return g4_visit(json_schema::kids[nd.kids_at], at, len); }
    var alts = peg::choice([]);
    var loose = false;
    for i in nd.kids_n {
        let kid = json_schema::kids[json_schema::nodes[node].kids_at + i];
        if g4_shaped(kid) {
            let ca, cl = g4_child_name(at, len, str("-", i));
            let v = g4_visit(kid, ca, cl);
            g4_text.resize(ca);
            alts = peg::choice2(alts, v);
        } else {
            loose = true;
        }
    }
    if loose { alts = peg::choice2(alts, peg::ref("gemma4-value")); }
    return peg::rule(g4_name(at, len), alts, false);
}

recursive fn g4_visit_array(node: i64, at: i64, len: i64) -> i64 {
    let ws = peg::space();
    let items = json_schema::nodes[node].items;
    var item = -1;
    if items >= 0 && g4_shaped(items) {
        let ca, cl = g4_child_name(at, len, "-item");
        item = g4_visit(items, ca, cl);
        g4_text.resize(ca);
    } else {
        item = peg::ref("gemma4-value");
    }
    let c = peg::literal(",");
    let z = peg::zero_or_more(peg::chain([peg::ci(c), peg::ci(ws), peg::ci(item)]));
    let elements = peg::seq2(item, z);
    // literal("[") + ws + (literal("]") | (elements + ws + literal("]")))
    let e2 = peg::literal("]");
    let full = peg::chain([peg::ci(elements), peg::ci(ws), peg::ci(e2)]);
    let e1 = peg::literal("]");
    let ch = peg::choice2(e1, full);
    let o = peg::literal("[");
    return peg::rule(g4_name(at, len), peg::tag(G4_ARRAY, peg::chain([peg::ci(o), peg::ci(ws), peg::ci(ch)])), false);
}

recursive fn g4_visit_tuple(node: i64, at: i64, len: i64) -> i64 {
    let ws = peg::space();
    var items = peg::seq([]);
    for i in json_schema::nodes[node].kids_n {
        if i > 0 {
            let c = peg::literal(",");
            items = peg::chain([peg::ci(items), peg::ci(c), peg::ci(ws)]);
        }
        let kid = json_schema::kids[json_schema::nodes[node].kids_at + i];
        let ca, cl = g4_child_name(at, len, str("-", i));
        let v = g4_visit(kid, ca, cl);
        g4_text.resize(ca);
        items = peg::seq2(items, v);
    }
    let e = peg::literal("]");
    let o = peg::literal("[");
    return peg::rule(g4_name(at, len), peg::tag(G4_ARRAY, peg::chain([peg::ci(o), peg::ci(ws), peg::ci(items), peg::ci(ws), peg::ci(e)])), false);
}

fn lower_less(a: const u8[:], b: const u8[:]) -> bool {
    for i in min(a.len, b.len) {
        let x = if a[i] >= 'A' && a[i] <= 'Z' { a[i] + 32 } else { a[i] };
        let y = if b[i] >= 'A' && b[i] <= 'Z' { b[i] + 32 } else { b[i] };
        if x != y { return x < y; }
    }
    return a.len < b.len;
}

// The properties in the order the template sorts them (case-insensitive),
// each required or optional, then any others the schema allows.
recursive fn g4_visit_object(node: i64, at: i64, len: i64) -> i64 {
    let ws = peg::space();
    let n = json_schema::prop_count(node);
    let mark = g4_props.len;
    for k in n { g4_props.push(k); }
    stable_sort(g4_props[mark..g4_props.len]) { a, b => lower_less(json_schema::prop_name(node, a), json_schema::prop_name(node, b)) };
    let additional = json_schema::nodes[node].additional >= 0;
    if n == 0 {
        g4_props.resize(mark);
        if additional { return peg::ref("gemma4-dict"); }
        let e = peg::literal("}");
        let o = peg::literal("{");
        return peg::rule(g4_name(at, len), peg::tag(G4_DICT, peg::chain([peg::ci(o), peg::ci(ws), peg::ci(e)])), false);
    }
    var rest = -1;
    var first = -1;
    if additional {
        let kv = peg::ref("gemma4-dict-kv");
        let c = peg::literal(",");
        rest = peg::zero_or_more(peg::chain([peg::ci(c), peg::ci(ws), peg::ci(kv)]));
        first = peg::optional(peg::seq2(kv, rest));
    }
    var i = n;
    while i > 0 {
        i--;
        let k = g4_props[mark + i];
        let pnode = json_schema::prop_node(node, k);
        let required = json_schema::prop_required(node, k);
        let ca, cl = g4_child_name(at, len, str("-", i));
        let v = g4_visit(pnode, ca, cl);
        g4_text.resize(ca);
        let key = g4_key(json_schema::prop_name(node, k));
        let kv = peg::tag(G4_DICT_KV, peg::chain([peg::ci(key), peg::ci(ws), peg::ci(v)]));
        var rest_i = -1;
        var first_i = -1;
        {
            let c = peg::literal(",");
            let r0 = peg::chain([peg::ci(c), peg::ci(ws), peg::ci(kv)]);
            rest_i = if rest >= 0 { peg::seq2(r0, rest) } else { r0 };
        }
        first_i = if rest >= 0 { peg::seq2(kv, rest) } else { kv };
        if !required {
            let c = peg::literal(",");
            let r0 = peg::optional(peg::chain([peg::ci(c), peg::ci(ws), peg::ci(kv)]));
            rest_i = if rest >= 0 { peg::seq2(r0, rest) } else { r0 };
            first_i = if first >= 0 { peg::choice2(first_i, first) } else { peg::optional(first_i) };
        }
        if i > 0 {
            let ra, rl = g4_child_name(at, len, str("-rest-", i));
            rest = peg::rule(g4_name(ra, rl), rest_i, false);
            g4_text.resize(ra);
        }
        first = first_i;
    }
    g4_props.resize(mark);
    let e = peg::literal("}");
    let o = peg::literal("{");
    return peg::rule(g4_name(at, len), peg::tag(G4_DICT, peg::chain([peg::ci(o), peg::ci(ws), peg::ci(first), peg::ci(ws), peg::ci(e)])), false);
}

// The arguments' parser of a tool whose parameters are an object schema.
fn g4_schema_parser(root_name: const u8[:], node: i64) -> i64 {
    g4_text.clear();
    g4_text.append(root_name);
    g4_root_len = root_name.len;
    g4_props.clear();
    g4_depth = 0;
    g4_ref_targets.clear();
    g4_ref_text.clear();
    g4_ref_at.clear();
    return g4_visit(node, 0, root_name.len);
}

fn init_gemma4(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    if g.add_generation_prompt && ends_with(chat_render::prompt, "<turn|>\n") {
        // after content and a tool call the template adds no model turn, which
        // keeps the model from its reasoning tokens
        gp.clear();
        gp.append("<|turn>model\n");
        chat_render::append_part(gp, 0);
    }
    chat_render::format = chat_render::Format.PegGemma4;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append("<|channel>thought");
    chat_render::list_push(chat_render::thinking_ends, "<channel|>");
    // a tool call may start before the thought channel is closed; <channel|> stays first, the budget sampler forces it
    chat_render::list_push(chat_render::thinking_ends, "<|tool_call>");
    preserve("<|channel>");
    preserve("<channel|>");
    preserve("<|tool_call>");
    preserve("<tool_call|>");
    preserve("<|turn>");
    chat_render::add_delim(chat_render::Role.User, "<|turn>user");
    chat_render::add_delim(chat_render::Role.Assistant, "<|turn>model");
    if chat_render::has_continuation(g) {
        gp.clear();
        if ends_with(chat_render::prompt, "<turn|>\n") { gp.append("<|turn>model\n"); }
        gp.append("<|channel>thought\n");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append("<channel|>"); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    peg::begin();
    peg::use_tokens = peg::n_tokens() > 0;     // build_chat_peg_parser(inputs.specials, ...)
    let sm = peg::literal("model\n");
    let start = peg::rule("start", peg::optional(peg::seq2(peg::token("<|turn>"), sm)), false);
    let channel_start = peg::token("<|channel>");
    let channel_end = peg::token("<channel|>");
    let think_start = peg::seq2(channel_start, peg::literal("thought"));
    let tool_call_start = peg::token("<|tool_call>");
    // the model may start a tool call before closing the thought channel
    let think_end = peg::choice2(channel_end, peg::peek(tool_call_start));
    if extract {
        let r = chat_peg::reasoning(peg::until_p(peg::choice2(channel_end, tool_call_start)));
        let s = peg::space();
        peg::rule("thought", peg::chain([peg::ci(think_start), peg::ci(s), peg::ci(r), peg::ci(think_end)]), false);
    } else {
        let u = peg::until_p(peg::choice2(channel_end, tool_call_start));
        let s = peg::space();
        peg::rule("thought", chat_peg::content(peg::chain([peg::ci(think_start), peg::ci(s), peg::ci(u), peg::ci(think_end)])), false);
    }
    // gbnf(zero_or_more(channel_start + negate(literal("thought"))), "")
    let nt = peg::negate(peg::literal("thought"));
    let consume_empty_channels = peg::gbnf(peg::zero_or_more(peg::seq2(channel_start, nt)), "");
    // (peek(channel_start) + consume_empty_channels + ref("thought")) | negate(channel_start)
    let no_channel = peg::negate(channel_start);
    let tref = peg::ref("thought");
    let pk = peg::peek(channel_start);
    let thought = peg::choice2(peg::chain([peg::ci(pk), peg::ci(consume_empty_channels), peg::ci(tref)]), no_channel);
    var root = -1;
    if rf {
        // "```json" << content(schema(json(), ...)) << "```"
        let l1 = peg::literal("```json");
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let a = peg::spaced(l1, c);
        let l2 = peg::literal("```");
        let response_format = peg::spaced(a, l2);
        let o = peg::optional(thought);
        root = peg::chain([peg::ci(start), peg::ci(o), peg::ci(response_format)]);
    } else if tools && g.tool_choice != chat_render::ToolChoice.None {
        gemma4_value_rules();
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            // the arguments in the shape of the parameters when they are an object, else any dict
            var args = peg::ref("gemma4-dict");
            let doc = chat_peg::params_schema(func);
            if doc >= 0 && json_schema::nodes[doc].kind == json_schema::Kind.Object {
                args = g4_schema_parser(str("tool-", i, "-args"), doc);
            }
            let pk2 = peg::peek(peg::literal("{"));
            let open = chat_peg::tool_open(peg::seq2(chat_peg::tool_name(peg::literal(name)), pk2));
            let ta = chat_peg::tool_args(args);
            let r = peg::rule(str("tool-", i), chat_peg::tool(peg::seq([open, ta])), false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        let tce = peg::token("<tool_call|>");
        let tcl = peg::literal("call:");
        let tool_call_rest = peg::chain([peg::ci(tcl), peg::ci(tool_choice), peg::ci(tce)]);
        let tool_call = peg::rule("tool-call", peg::seq2(tool_call_start, tool_call_rest), false);
        let more = if g.parallel_tool_calls { peg::zero_or_more(tool_call) } else { peg::eps() };
        let tool_calls = peg::trigger_rule_sr("tool-calls", tool_call_start, peg::seq2(tool_call_rest, more));
        if g.tool_choice == chat_render::ToolChoice.Required {
            root = peg::chain([peg::ci(start), peg::ci(thought), peg::ci(tool_calls)]);
        } else {
            let scan = peg::rule("scan-to-toolcall", peg::until_p(tool_call_start), false);
            let cu = peg::until_p(peg::choice([channel_start, channel_end, tool_call_start]));
            let content = peg::rule("content", chat_peg::content(cu), false);
            let message = peg::rule("message", peg::seq2(thought, content), false);
            let ot = peg::optional(tool_calls);
            let z = peg::zero_or_more(message);
            root = peg::chain([peg::ci(start), peg::ci(z), peg::ci(scan), peg::ci(ot)]);
        }
    } else {
        // the content may end with an empty thought block, or a stray <channel|>
        let cu = peg::until_p(peg::choice2(channel_start, channel_end));
        let content = peg::rule("content", chat_peg::content(cu), false);
        let message = peg::rule("message", peg::seq2(thought, content), false);
        root = peg::seq2(start, peg::one_or_more(message));
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar_as(false, !(rf || (tools && g.tool_choice == chat_render::ToolChoice.Required)));
    }
}

//
// the Gemma 4 mapper (common_chat_peg_gemma4_mapper)
//

fn node_partial(n: i64) -> bool { peg::nodes[n].partial }
fn node_kids(n: i64) -> i64 { peg::nodes[n].kids_n }

// The nearest descendants with the tag, through the rules wrapped around them, onto out.
recursive fn gemma4_collect(n: i64, tag: const u8[:], out: i64[>..<]&) {
    for k in node_kids(n) {
        let c = peg::node_child(n, k);
        if peg::node_tag(c) == tag { out.push(c); } else { gemma4_collect(c, tag, out); }
    }
}

var g4_members: i64[>..<] = [];

recursive fn gemma4_to_json(out: u8[>..]&, n: i64) {
    let text = peg::node_text(n);
    if text.len == 0 { return; }
    let tag = peg::node_tag(n);
    if tag == G4_NUMBER || tag == G4_BOOL || tag == G4_NULL { out.append(text); return; }
    if tag == G4_STRING_CONTENT {
        var sanitized: u8[>..] = [];
        peg::sanitized_text(n, sanitized);
        chat_peg::escape_inner(out, sanitized);
        return;
    }
    if tag == G4_STRING {
        out.push('"');
        for k in node_kids(n) { gemma4_to_json(out, peg::node_child(n, k)); }
        if !node_partial(n) { out.push('"'); }
        return;
    }
    if tag == G4_ARRAY {
        out.push('[');
        for k in node_kids(n) {
            if k > 0 { out.push(','); }
            gemma4_to_json(out, peg::node_child(n, k));
        }
        if !node_partial(n) { out.push(']'); }
        return;
    }
    if tag == G4_DICT_KEY {
        let name_id = peg::find_by_tag(n, G4_DICT_KEY_NAME, 1000000);
        out.push('"');
        if name_id >= 0 { chat_peg::escape_inner(out, peg::node_text(name_id)); }
        if !node_partial(n) { out.append("\":"); }
        return;
    }
    if tag == G4_DICT {
        let mark = g4_members.len;
        gemma4_collect(n, G4_DICT_KV, g4_members);
        out.push('{');
        for k in g4_members.len - mark {
            if k > 0 { out.push(','); }
            gemma4_to_json(out, g4_members[mark + k]);
        }
        g4_members.resize(mark);
        if !node_partial(n) { out.push('}'); }
        return;
    }
    // members, rules and other wrappers
    for k in node_kids(n) { gemma4_to_json(out, peg::node_child(n, k)); }
}

recursive fn gemma4_visit(n: i64) {
    let tag = peg::node_tag(n);
    if tag == "reasoning" { peg::sanitized_text(n, chat_peg::reasoning_text); return; }
    if tag == "content" { peg::sanitized_text(n, chat_peg::content_text); return; }
    if tag == "tool" {
        let name_id = peg::find_by_tag(n, "tool-name", 3);
        let args_id = peg::find_by_tag(n, "tool-args", 3);
        if name_id >= 0 && args_id >= 0 && !node_partial(name_id) {
            var args: u8[>..] = [];
            if node_kids(args_id) > 0 { gemma4_to_json(args, peg::node_child(args_id, 0)); }
            let nm = chat_peg::keep(peg::node_text(name_id));
            let a = chat_peg::keep(args);
            chat_peg::calls.push(chat_peg::Call { name: nm, arguments: a, id: chat_peg::S { .. } });
        }
        return;
    }
    for k in node_kids(n) { gemma4_visit(peg::node_child(n, k)); }
}

fn map_gemma4() {
    chat_peg::mapper_reset();
    for n in peg::result_nodes { gemma4_visit(n); }
}

//
// TranslateGemma (translate-gemma.cpp)
//

fn context_string(g: chat_render::Gen, key: const u8[:], def: const u8[:]) -> u8[>..] {
    if g.extra_context.len == 0 { return str(def); }
    let v = json_schema::json_value(g.extra_context);
    let x = chat_peg::jget(v, key);
    if x >= 0 && json_schema::json_kind(x) == json_schema::JsonKind.String { return str(json_schema::json_str(x)); }
    if x < 0 { write_stderr(str("TranslateGemma: ", key, " not set in chat_template_kwargs, defaulting to en-GB\n")); }
    return str(def);
}

fn init_translate_gemma(t: chat_render::Template, g: chat_render::Gen) {
    let src_lang = context_string(g, "source_lang_code", "en-GB");
    let tgt_lang = context_string(g, "target_lang_code", "en-GB");
    // the users' content in the template's schema, with the languages
    var adjusted: u8[>..] = [];
    var ok = false;
    fn adjust() {
        jinja::reset();
        let arr = jinja::from_json(g.messages, 0);
        for i in jinja::arr_len(arr) {
            let m = jinja::arr_at(arr, i);
            guard role_of(m) == "user" else { continue; }
            var text: u8[>..] = [];
            let c = jinja::obj_get_name(m, "content");
            if c >= 0 && jinja::kind(c) == jinja::ValKind.String {
                text.append(jinja::sbytes(c));
            } else if c >= 0 && jinja::kind(c) == jinja::ValKind.Array {
                for k in jinja::arr_len(c) {
                    if text.len > 0 { text.push(10); }
                    let tx = jinja::obj_get_name(jinja::arr_at(c, k), "text");
                    if tx >= 0 && jinja::kind(tx) == jinja::ValKind.String { text.append(jinja::sbytes(tx)); }
                }
            }
            let part = jinja::mk_object();
            jinja::obj_set_name(part, "type", jinja::mk_str("text", 0));
            jinja::obj_set_name(part, "text", jinja::mk_str(text, 0));
            jinja::obj_set_name(part, "source_lang_code", jinja::mk_str(src_lang, 0));
            jinja::obj_set_name(part, "target_lang_code", jinja::mk_str(tgt_lang, 0));
            let parts = jinja::mk_array();
            jinja::arr_push(parts, part);
            jinja::obj_set_name(m, "content", parts);
        }
        chat_render::dump(adjusted, arr);
        ok = true;
    }
    exception::try<jinja::Fail>(adjust);
    if !ok { fail_render(); }
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { has_messages: true, messages: adjusted, .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<start_of_turn>model\n");
        gp.append(g.continue_content);
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let l = peg::literal(gp);
    let c = chat_peg::content(peg::rest());
    chat_render::parser = peg::build(peg::spaced(l, c));
}

//
// GigaChat 3 (gigachat-v3.cpp)
//

fn init_gigachat_v3(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    preserve("<|message_sep|>\n\n");
    preserve("<|role_sep|>\n");
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("assistant<|role_sep|>\n");
        gp.append(g.continue_content);
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let tools = has_tools();
    var include = tools && g.tool_choice != chat_render::ToolChoice.None;
    let prefix = "<|message_sep|>\n\nfunction call<|role_sep|>\n";
    peg::begin();
    var ret = peg::eps();
    if tools && g.tool_choice != chat_render::ToolChoice.None {
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = chat_peg::jget(json_schema::json_at(tools_v, i), "function");
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            // json_member("name", "\"" + tool_name(literal(name)) + "\"")
            let tn = chat_peg::tool_name(peg::literal(name));
            let quoted = peg::chain([peg::cs("\""), peg::ci(tn), peg::cs("\"")]);
            let tool_name = peg::json_member("name", quoted);
            let j = peg::json();
            let node = chat_peg::params_schema(func);
            let ta = chat_peg::tool_args(peg::schema(j, str("tool-", i, "-schema"), node, false));
            let tool_args = peg::json_member("arguments", ta);
            let open = chat_peg::tool_open(peg::spaced(peg::literal("{"), tool_name));
            // tool_open << "," << tool_args << "}"
            let comma = peg::literal(",");
            let a = peg::spaced(open, comma);
            let b = peg::spaced(a, tool_args);
            let close = peg::literal("}");
            let r = peg::rule(str("tool-", i), peg::spaced(b, close), false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        let min_calls = if g.tool_choice == chat_render::ToolChoice.Required { 1 } else { 0 };
        let l = peg::literal(prefix);
        let tool_call = peg::rule("tool-call", peg::seq2(l, tool_choice), false);
        let tool_calls = peg::trigger_rule("tool-call-root", peg::repeat(tool_call, min_calls, 1));
        let c = chat_peg::content(peg::until("<|message_sep|>\n\n"));
        ret = peg::spaced(c, tool_calls);
    } else {
        include = false;
        ret = chat_peg::content(peg::rest());
    }
    let l = peg::literal("assistant<|role_sep|>\n");
    chat_render::parser = peg::build(peg::seq2(l, ret));
    if include {
        build_grammar(tools && g.tool_choice == chat_render::ToolChoice.Auto);
        chat_render::add_trigger(chat_render::Trigger.Word, prefix);
    }
}

//
// Functionary v3.2 (functionary-v3-2.cpp)
//

fn init_functionary_v3_2(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    preserve(">>>all");
    let tools = has_tools();
    let include = tools && g.tool_choice != chat_render::ToolChoice.None;
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<|start_header_id|>assistant<|end_header_id|>\n\n>>>all\n");
        gp.append(g.continue_content);
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    // >>>all\n{content}, up to the next >>> when there are tools
    let c1 = chat_peg::content(peg::until(">>>"));
    let content_until_tool = peg::seq2(peg::literal("all\n"), c1);
    let c2 = chat_peg::content(peg::rest());
    let content_until_end = peg::seq2(peg::literal("all\n"), c2);
    let generation_prompt = peg::literal("<|start_header_id|>assistant<|end_header_id|>\n\n>>>");
    var root = -1;
    if !tools || g.tool_choice == chat_render::ToolChoice.None {
        let e = peg::end();
        root = peg::chain([peg::ci(generation_prompt), peg::ci(content_until_end), peg::ci(e)]);
    } else {
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            // tool(tool_open(tool_name(literal(name)) + literal("\n")) + tool_args(schema(json(), ...)))
            let j = peg::json();
            let node = chat_peg::params_schema(func);
            let ta = chat_peg::tool_args(peg::schema(j, str("tool-", i, "-schema"), node, false));
            let nl = peg::literal("\n");
            let open = chat_peg::tool_open(peg::seq2(chat_peg::tool_name(peg::literal(name)), nl));
            let r = peg::rule(str("tool-", i), chat_peg::tool(peg::seq2(open, ta)), false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        let content_only = content_until_end;
        let tools_only = peg::trigger_rule("tools", peg::one_or_more(tool_choice));
        let content_and_tools = peg::seq2(content_until_tool, tools_only);
        var ret = peg::eps();
        if g.tool_choice == chat_render::ToolChoice.Required {
            if g.parallel_tool_calls {
                let e = peg::end();
                ret = peg::seq2(peg::choice([content_and_tools, tools_only]), e);
            } else {
                let e = peg::end();
                let a = peg::seq2(content_until_tool, tool_choice);
                ret = peg::seq2(peg::choice([a, tools_only]), e);
            }
        } else if g.parallel_tool_calls {
            let e = peg::end();
            ret = peg::seq2(peg::choice([content_and_tools, content_only, tools_only]), e);
        } else {
            let content_and_tool = peg::seq2(content_until_tool, tool_choice);
            let e = peg::end();
            ret = peg::seq2(peg::choice([content_and_tool, content_only, tool_choice]), e);
        }
        root = peg::seq2(generation_prompt, ret);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(g.tool_choice == chat_render::ToolChoice.Auto);
        chat_render::add_trigger(chat_render::Trigger.Pattern, ">>>(?!all)");
    }
}

//
// Cohere2 MoE, North Code (cohere2moe.cpp)
//

fn init_cohere2moe(t: chat_render::Template, g: chat_render::Gen) {
    let TURN_START = "<|START_OF_TURN_TOKEN|>";
    let TURN_END = "<|END_OF_TURN_TOKEN|>";
    let CHATBOT = "<|CHATBOT_TOKEN|>";
    let THINK_START = "<|START_THINKING|>";
    let THINK_END = "<|END_THINKING|>";
    let TEXT_START = "<|START_TEXT|>";
    let TEXT_END = "<|END_TEXT|>";
    let ACTION_START = "<|START_ACTION|>";
    let ACTION_END = "<|END_ACTION|>";
    let GEN_PREFIX = str(TURN_START, CHATBOT);
    // the message delimiters: a tool result is the system's token then <|START_TOOL_RESULT|>, so before the system's
    chat_render::add_delim(chat_render::Role.Assistant, GEN_PREFIX);
    chat_render::add_delim(chat_render::Role.User, str(TURN_START, "<|USER_TOKEN|>"));
    chat_render::add_delim(chat_render::Role.Tool, str(TURN_START, "<|SYSTEM_TOKEN|><|START_TOOL_RESULT|>"));
    chat_render::add_delim(chat_render::Role.System, str(TURN_START, "<|SYSTEM_TOKEN|>"));
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append(THINK_START);
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    for tk in [TURN_START, TURN_END, CHATBOT, "<|USER_TOKEN|>", "<|SYSTEM_TOKEN|>", THINK_START, THINK_END, TEXT_START, TEXT_END,
               ACTION_START, ACTION_END, "<|START_TOOL_RESULT|>", "<|END_TOOL_RESULT|>"] { preserve(tk); }
    let tools = has_tools();
    let rf = has_response_format();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(GEN_PREFIX);
        gp.append(THINK_START);
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(TEXT_START); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let generation_prompt = peg::literal(GEN_PREFIX);
    let end = peg::end();
    var reasoning = peg::eps();
    if extract {
        let o = peg::optional(peg::literal(THINK_END));
        let r = chat_peg::reasoning(peg::until_one_of([THINK_END, TEXT_START, ACTION_START]));
        let l = peg::literal(THINK_START);
        reasoning = peg::optional(peg::chain([peg::ci(l), peg::ci(r), peg::ci(o)]));
    } else {
        let o = peg::optional(peg::literal(THINK_END));
        let u = peg::until_one_of([THINK_END, TEXT_START, ACTION_START]);
        let l = peg::literal(THINK_START);
        reasoning = peg::optional(chat_peg::content(peg::chain([peg::ci(l), peg::ci(u), peg::ci(o)])));
    }
    var text_content = -1;
    if rf {
        let o = peg::optional(peg::literal(TEXT_END));
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let l = peg::literal(TEXT_START);
        text_content = peg::chain([peg::ci(l), peg::ci(c), peg::ci(o)]);
    } else {
        let o = peg::optional(peg::literal(TEXT_END));
        let c = chat_peg::content(peg::until(TEXT_END));
        let l = peg::literal(TEXT_START);
        text_content = peg::chain([peg::ci(l), peg::ci(c), peg::ci(o)]);
    }
    var root = -1;
    if !tools || g.tool_choice == chat_render::ToolChoice.None {
        let o = peg::optional(peg::literal(TURN_END));
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(text_content), peg::ci(o), peg::ci(end)]);
    } else {
        let require_tools = g.tool_choice == chat_render::ToolChoice.Required;
        let tool_calls = chat_peg::standard_json_tools(ACTION_START, ACTION_END, tools_v, g.parallel_tool_calls, true,
            "tool_name", "parameters", true, false, "", "tool_call_id", ["tool_call_id", "tool_name", "parameters"], false);
        // content and tool calls exclude each other
        let body = if require_tools { tool_calls } else { peg::choice([tool_calls, text_content]) };
        let o = peg::optional(peg::literal(TURN_END));
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(body), peg::ci(o), peg::ci(end)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!rf && g.tool_choice == chat_render::ToolChoice.Auto);
        chat_render::add_trigger(chat_render::Trigger.Word, ACTION_START);
    }
}

//
// Kimi K2 Thinking (kimi-k2.cpp)
//

fn init_kimi_k2(t: chat_render::Template, g: chat_render::Gen) {
    let SECTION_BEGIN = "<|tool_calls_section_begin|>";
    let SECTION_END = "<|tool_calls_section_end|>";
    let CALL_BEGIN = "<|tool_call_begin|>";
    let ARGS_BEGIN = "<|tool_call_argument_begin|>";
    let CALL_END = "<|tool_call_end|>";
    let THINK_START = "<think>";
    let THINK_END = "</think>";
    let GEN_PROMPT = "<|im_assistant|>assistant<|im_middle|>";
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    for tk in [SECTION_BEGIN, SECTION_END, CALL_BEGIN, ARGS_BEGIN, CALL_END, THINK_START, THINK_END] { preserve(tk); }
    let tools = has_tools();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = tools && g.tool_choice != chat_render::ToolChoice.None;
    chat_render::thinking_start.append(THINK_START);
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(GEN_PROMPT);
        gp.append(THINK_START);
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let end = peg::end();
    var reasoning = -1;
    if extract {
        // optional(THINK_START + reasoning(until_one_of(...)) + optional(literal(THINK_END)))
        let o = peg::optional(peg::literal(THINK_END));
        let r = chat_peg::reasoning(peg::until_one_of([THINK_END, "<|tool_calls_section_begin|>", "<|tool_call_begin|>"]));
        reasoning = peg::optional(peg::chain([peg::cs(THINK_START), peg::ci(r), peg::ci(o)]));
    } else {
        reasoning = peg::eps();
    }
    let generation_prompt = peg::literal(GEN_PROMPT);
    var root = -1;
    if !tools || g.tool_choice == chat_render::ToolChoice.None {
        let c = chat_peg::content(peg::rest());
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c), peg::ci(end)]);
    } else {
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            // tool_id("functions." + tool_name(literal(name)) + ":" + chars("[0-9]", 1, -1))
            let ch = peg::chars("[0-9]", 1, -1);
            let colon = peg::literal(":");
            let tn = chat_peg::tool_name(peg::literal(name));
            let fl = peg::literal("functions.");
            let tool_id = chat_peg::tool_id(peg::chain([peg::ci(fl), peg::ci(tn), peg::ci(colon), peg::ci(ch)]));
            // tool(tool_open(tool_id + ARGS_BEGIN) + tool_args(schema(...)) + tool_close(optional(CALL_END)))
            let tc = chat_peg::tool_close(peg::optional(peg::literal(CALL_END)));
            let j = peg::json();
            let node = chat_peg::params_schema(func);
            let ta = chat_peg::tool_args(peg::schema(j, str("tool-", i, "-schema"), node, false));
            let ab = peg::literal(ARGS_BEGIN);
            let open = chat_peg::tool_open(peg::seq2(tool_id, ab));
            let tp = chat_peg::tool(peg::chain([peg::ci(open), peg::ci(ta), peg::ci(tc)]));
            let r = peg::rule(str("tool-", i), tp, false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        let min_calls = if g.tool_choice == chat_render::ToolChoice.Required { 1 } else { 0 };
        let max_calls = if g.parallel_tool_calls { -1 } else { 1 };
        // rule("tool-calls", optional(SECTION_BEGIN) + trigger_rule("tool-call", repeat(CALL_BEGIN + tool_choice) + optional(SECTION_END)))
        let o2 = peg::optional(peg::literal(SECTION_END));
        let rep = peg::repeat(peg::chain([peg::cs(CALL_BEGIN), peg::ci(tool_choice)]), min_calls, max_calls);
        let tr = peg::trigger_rule("tool-call", peg::seq2(rep, o2));
        let o1 = peg::optional(peg::literal(SECTION_BEGIN));
        let tool_calls = peg::rule("tool-calls", peg::seq2(o1, tr), false);
        let before = chat_peg::content(peg::until_one_of([SECTION_BEGIN, CALL_BEGIN]));
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(before), peg::ci(tool_calls), peg::ci(end)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(g.tool_choice == chat_render::ToolChoice.Auto);
        chat_render::add_trigger(chat_render::Trigger.Word, "<|tool_call_begin|>");
    }
}

//
// Kimi K3 (kimi-k3.cpp)
//

fn init_kimi_k3(t: chat_render::Template, g: chat_render::Gen) {
    // the message delimiters
    chat_render::add_delim(chat_render::Role.Assistant, "<|open|>message role=\"assistant\"<|sep|>");
    chat_render::add_delim(chat_render::Role.User, "<|open|>message role=\"user\"<|sep|>");
    chat_render::add_delim(chat_render::Role.Tool, "<|open|>message role=\"tool\"");
    chat_render::add_delim(chat_render::Role.System, "<|open|>message role=\"system\"");
    let SEP = "<|sep|>";
    let MSG_START = "<|open|>message role=\"assistant\"<|sep|>";
    let THINK_START = "<|open|>think<|sep|>";
    let THINK_END = "<|close|>think<|sep|>";
    let RESP_START = "<|open|>response<|sep|>";
    let RESP_END = "<|close|>response<|sep|>";
    let TOOLS_START = "<|open|>tools<|sep|>";
    let TOOLS_END = "<|close|>tools<|sep|>";
    let CALL_START = "<|open|>call tool=\"";
    let CALL_END = "<|close|>call<|sep|>";
    let ARG_START = "<|open|>argument key=\"";
    let ARG_END = "<|close|>argument<|sep|>";
    let MSG_END = "<|close|>message<|sep|>";
    let EOM_TOKEN = "<|end_of_msg|>";
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    // only the markers are special tokens
    for tk in ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"] { preserve(tk); }
    chat_render::thinking_start.append(THINK_START);
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    let tools = has_tools();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = tools && g.tool_choice != chat_render::ToolChoice.None;
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(MSG_START);
        gp.append(THINK_START);
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(RESP_START); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let end = peg::end();
    let start = peg::optional(peg::literal(MSG_START));
    let think_body = if extract { chat_peg::reasoning(peg::until_one_of([THINK_END, RESP_START])) } else { chat_peg::content(peg::until_one_of([THINK_END, RESP_START])) };
    // optional(optional(THINK_START) + think_body + optional(THINK_END))
    let ro2 = peg::optional(peg::literal(THINK_END));
    let ro1 = peg::optional(peg::literal(THINK_START));
    let reasoning = peg::optional(peg::chain([peg::ci(ro1), peg::ci(think_body), peg::ci(ro2)]));
    // optional(RESP_START) + content(until_one_of(...)) + optional(RESP_END)
    let po2 = peg::optional(peg::literal(RESP_END));
    let pc = chat_peg::content(peg::until_one_of([RESP_END, TOOLS_START, MSG_END]));
    let po1 = peg::optional(peg::literal(RESP_START));
    let response = peg::chain([peg::ci(po1), peg::ci(pc), peg::ci(po2)]);
    let to2 = peg::optional(peg::literal(EOM_TOKEN));
    let to1 = peg::optional(peg::literal(MSG_END));
    let trailer = peg::seq2(to1, to2);
    var root = -1;
    if !tools || g.tool_choice == chat_render::ToolChoice.None {
        root = peg::chain([peg::ci(start), peg::ci(reasoning), peg::ci(response), peg::ci(trailer), peg::ci(end)]);
    } else {
        var tool_choices = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            let schema = chat_peg::tool_parameters(func);
            var args = peg::eps();
            let props = chat_peg::jget(schema, "properties");
            if props >= 0 && json_schema::json_len(props) > 0 {
                var arg_choices = peg::choice([]);
                for k in json_schema::json_len(props) {
                    let key = str(json_schema::json_key(props, k));
                    let pv = json_schema::json_at(props, k);
                    var ty = str("string");
                    let tyv = chat_peg::jget(pv, "type");
                    if tyv >= 0 && json_schema::json_kind(tyv) == json_schema::JsonKind.String { ty = str(json_schema::json_str(tyv)); }
                    let value = if ty == "string" { chat_peg::tool_arg_string_value(peg::until(ARG_END)) } else { chat_peg::tool_arg_value(peg::until(ARG_END)) };
                    // the trailing type="..." attribute skipped: anything up to <|sep|>
                    let close = chat_peg::tool_arg_close(peg::literal(ARG_END));
                    let ls = peg::literal(SEP);
                    let u = peg::until(SEP);
                    let q = peg::literal("\"");
                    let tan = chat_peg::tool_arg_name(peg::literal(key));
                    let open = chat_peg::tool_arg_open(peg::literal(ARG_START));
                    let arg = chat_peg::tool_arg(peg::chain([peg::ci(open), peg::ci(tan), peg::ci(q), peg::ci(u), peg::ci(ls), peg::ci(value), peg::ci(close)]));
                    let r = peg::rule(str("kimi-k3-arg-", i, "-", k), arg, false);
                    arg_choices = peg::choice2(arg_choices, r);
                }
                args = peg::zero_or_more(arg_choices);
            }
            // the trailing index="N" attribute skipped the same way
            let tc = chat_peg::tool_close(peg::literal(CALL_END));
            let ta = chat_peg::tool_args(args);
            let ls = peg::literal(SEP);
            let u = peg::until(SEP);
            let q = peg::literal("\"");
            let tn = chat_peg::tool_name(peg::literal(name));
            let cs = peg::literal(CALL_START);
            let open = chat_peg::tool_open(peg::chain([peg::ci(cs), peg::ci(tn), peg::ci(q), peg::ci(u), peg::ci(ls)]));
            let call = chat_peg::tool(peg::chain([peg::ci(open), peg::ci(ta), peg::ci(tc)]));
            let r = peg::rule(str("kimi-k3-tool-", i), call, false);
            tool_choices = peg::choice2(tool_choices, r);
        }
        // one tools section, then the message closed (in the trigger rule, or
        // the lazy grammar rejects the closer once calls have started)
        let e2 = peg::optional(peg::literal(EOM_TOKEN));
        let e1 = peg::optional(peg::literal(MSG_END));
        let te = peg::literal(TOOLS_END);
        let oom = peg::one_or_more(tool_choices);
        let ts = peg::literal(TOOLS_START);
        let section = peg::trigger_rule("kimi-k3-tool-call", peg::chain([peg::ci(ts), peg::ci(oom), peg::ci(te), peg::ci(e1), peg::ci(e2)]));
        let tools_p = if g.tool_choice == chat_render::ToolChoice.Required { section } else { peg::optional(section) };
        root = peg::chain([peg::ci(start), peg::ci(reasoning), peg::ci(response), peg::ci(tools_p), peg::ci(trailer), peg::ci(end)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(g.tool_choice != chat_render::ToolChoice.Required);
        chat_render::add_trigger(chat_render::Trigger.Word, TOOLS_START);
    }
}

//
// Ministral 3, Magistral (ministral3.cpp)
//

fn init_ministral_3(t: chat_render::Template, g: chat_render::Gen) {
    // the system and assistant messages as typed blocks: thinking, then text
    var adjusted: u8[>..] = [];
    var ok = false;
    fn adjust() {
        jinja::reset();
        let arr = jinja::from_json(g.messages, 0);
        let out = jinja::mk_array();
        for i in jinja::arr_len(arr) {
            let m = jinja::arr_at(arr, i);
            let role = role_of(m);
            if role != "system" && role != "assistant" { jinja::arr_push(out, m); continue; }
            let content = jinja::mk_array();
            let rc = jinja::obj_get_name(m, "reasoning_content");
            if rc >= 0 && jinja::kind(rc) == jinja::ValKind.String {
                let b = jinja::mk_object();
                jinja::obj_set_name(b, "type", jinja::mk_str("thinking", 0));
                jinja::obj_set_name(b, "thinking", rc);
                jinja::arr_push(content, b);
            }
            let c = jinja::obj_get_name(m, "content");
            if c >= 0 {
                if jinja::kind(c) == jinja::ValKind.String {
                    let b = jinja::mk_object();
                    jinja::obj_set_name(b, "type", jinja::mk_str("text", 0));
                    jinja::obj_set_name(b, "text", c);
                    jinja::arr_push(content, b);
                } else if jinja::kind(c) == jinja::ValKind.Array {
                    for k in jinja::arr_len(c) { jinja::arr_push(content, jinja::arr_at(c, k)); }
                }
            }
            // the message, its content replaced and its reasoning_content gone
            let a = jinja::mk_object();
            var had_content = false;
            for k in jinja::obj_len(m) {
                let key = jinja::sbytes(jinja::obj_key(m, k));
                if key == "reasoning_content" { continue; }
                if key == "content" { jinja::obj_set_name(a, "content", content); had_content = true; continue; }
                jinja::obj_set_name(a, key, jinja::obj_value(m, k));
            }
            if !had_content { jinja::obj_set_name(a, "content", content); }
            jinja::arr_push(out, a);
        }
        chat_render::dump(adjusted, out);
        ok = true;
    }
    exception::try<jinja::Fail>(adjust);
    if !ok { fail_render(); }
    let tools = has_tools();
    let rf = has_response_format();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    var include = true;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append("[THINK]");
    chat_render::list_push(chat_render::thinking_ends, "[/THINK]");
    // a tool call may come inside the reasoning block
    chat_render::list_push(chat_render::thinking_ends, "[TOOL_CALLS]");
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { has_messages: true, messages: adjusted, .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    for tk in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"] { preserve(tk); }
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("[THINK]");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append("[/THINK]"); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let generation_prompt = peg::eps();
    var reasoning = -1;
    if extract {
        // [THINK] reasoning, ended by [/THINK] or by a tool call
        let ce = peg::literal("[/THINK]");
        let ct = peg::peek(peg::literal("[TOOL_CALLS]"));
        let close = peg::choice([ce, ct]);
        let r = chat_peg::reasoning(peg::until_one_of(["[/THINK]", "[TOOL_CALLS]"]));
        reasoning = peg::optional(peg::chain([peg::cs("[THINK]"), peg::ci(r), peg::ci(close)]));
    } else {
        reasoning = peg::eps();
    }
    var root = -1;
    if rf {
        // the JSON in code fences
        let l1 = peg::literal("```json");
        let a = peg::spaced(reasoning, l1);
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format", node, false));
        let b = peg::spaced(a, c);
        let l2 = peg::literal("```");
        root = peg::seq2(generation_prompt, peg::spaced(b, l2));
    } else if tools && g.tool_choice != chat_render::ToolChoice.None {
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            // tool_open(tool_name(literal(name)) + "[ARGS]") + tool_args(schema(...))
            let j = peg::json();
            let node = chat_peg::params_schema(func);
            let ta = chat_peg::tool_args(peg::schema(j, str("tool-", i, "-schema"), node, false));
            let tn = chat_peg::tool_name(peg::literal(name));
            let open = chat_peg::tool_open(peg::chain([peg::ci(tn), peg::cs("[ARGS]")]));
            let r = peg::rule(str("tool-", i), peg::seq2(open, ta), false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        let min_calls = if g.tool_choice == chat_render::ToolChoice.Required { 1 } else { 0 };
        let max_calls = if g.parallel_tool_calls { -1 } else { 1 };
        let tool_calls = peg::trigger_rule("tool-call", peg::repeat(peg::chain([peg::cs("[TOOL_CALLS]"), peg::ci(tool_choice)]), min_calls, max_calls));
        let c = chat_peg::content(peg::until("[TOOL_CALLS]"));
        let a = peg::spaced(reasoning, c);
        root = peg::seq2(generation_prompt, peg::spaced(a, tool_calls));
    } else {
        include = false;
        let c = chat_peg::content(peg::rest());
        root = peg::seq2(generation_prompt, peg::spaced(reasoning, c));
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!rf && tools && g.tool_choice == chat_render::ToolChoice.Auto);
        chat_render::add_trigger(chat_render::Trigger.Word, "[TOOL_CALLS]");
    }
}

//
// GPT-OSS and LLM-jp (gpt-oss.cpp, llm-jp-harmony.cpp)
//

// The messages with the reasoning as the "thinking" field the template
// reads, and no content where there are tool calls, into out.
fn harmony_messages(g: chat_render::Gen, out: u8[>..]&) {
    var ok = false;
    fn adjust() {
        jinja::reset();
        let arr = jinja::from_json(g.messages, 0);
        let res = jinja::mk_array();
        for i in jinja::arr_len(arr) {
            let m = jinja::arr_at(arr, i);
            let r = jinja::obj_get_name(m, "reasoning_content");
            if r >= 0 && jinja::kind(r) == jinja::ValKind.String {
                let drop_content = has_tool_calls(m);
                let a = jinja::mk_object();
                for k in jinja::obj_len(m) {
                    let key = jinja::sbytes(jinja::obj_key(m, k));
                    if drop_content && key == "content" { continue; }
                    jinja::obj_set_name(a, key, jinja::obj_value(m, k));
                }
                jinja::obj_set_name(a, "thinking", r);
                jinja::arr_push(res, a);
            } else {
                jinja::arr_push(res, m);
            }
        }
        chat_render::dump(out, res);
        ok = true;
    }
    exception::try<jinja::Fail>(adjust);
    if !ok { fail_render(); }
}

// common_chat_prompt::replace_last: the last from in the prompt's template
// parts (not the user's input) replaced with to.
fn prompt_replace_last(from: const u8[:], to: const u8[:]) {
    var k = chat_render::prompt_parts.len;
    while k > 0 {
        k--;
        let p = chat_render::prompt_parts[k];
        guard p.mark == 0 else { continue; }
        let start = if k == 0 { 0 } else { chat_render::prompt_parts[k - 1].end };
        let text = chat_render::prompt[start..p.end];
        var pos = -1;
        var i = 0;
        while i + from.len <= text.len { if text[i..i + from.len] == from { pos = i; } i++; }
        guard pos >= 0 else { continue; }
        // the prompt rebuilt with the part changed
        var out: u8[>..] = [];
        out.append(chat_render::prompt[..start + pos]);
        out.append(to);
        out.append(chat_render::prompt[start + pos + from.len..]);
        let delta = to.len - from.len;
        chat_render::prompt.clear();
        chat_render::prompt.append(out);
        for j in k..chat_render::prompt_parts.len { chat_render::prompt_parts[j].end += delta; }
        return;
    }
}

fn harmony_common(t: chat_render::Template, g: chat_render::Gen, gp: u8[>..]&) {
    var adjusted: u8[>..] = [];
    harmony_messages(g, adjusted);
    let ov = chat_render::Override { has_messages: true, messages: adjusted, .. };
    render(t, g, ov, gp);
    // during inference with no generation prompt, <|return|> is <|end|>
    if !g.add_generation_prompt { prompt_replace_last("<|return|>", "<|end|>"); }
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append("<|channel|>analysis<|message|>");
    chat_render::list_push(chat_render::thinking_ends, "<|end|>");
    for tk in ["<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>"] { preserve(tk); }
    chat_render::add_delim(chat_render::Role.Assistant, "<|start|>assistant");
    chat_render::add_delim(chat_render::Role.User, "<|start|>user");
    chat_render::add_delim(chat_render::Role.System, "<|start|>developer");
    chat_render::add_delim(chat_render::Role.System, "<|start|>system");
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<|start|>assistant<|channel|>analysis<|message|>");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content {
            gp.append("<|end|><|start|>assistant<|channel|>final<|message|>");
            gp.append(g.continue_content);
        }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
}

fn init_gpt_oss(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    harmony_common(t, g, gp);
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    peg::begin();
    peg::use_tokens = peg::n_tokens() > 0;     // build_chat_peg_parser(inputs.specials, ...)
    // the operands of + are made right to left (GCC); << and {...} left to right
    let la = peg::literal("assistant");
    let start_assistant = peg::seq2(peg::token("<|start|>"), la);
    let start = peg::rule("start", start_assistant, false);
    let end = peg::rule("end", peg::token("<|end|>"), false);
    let content = peg::rule("message-content", peg::until_p(peg::token("<|end|>")), false);
    let an = peg::literal("analysis");
    let co = peg::literal("commentary");
    let ca = peg::choice2(co, an);
    let channel = peg::seq2(peg::token("<|channel|>"), ca);
    let constrain_type = peg::chars("[A-Za-z0-9_-]", 1, -1);
    let cto = peg::optional(peg::token("<|constrain|>"));
    let cts = peg::chars("[ ]", 1, -1);
    let constraint = peg::optional(peg::chain([peg::ci(cts), peg::ci(cto), peg::ci(constrain_type)]));
    // gpt-oss-20b may put this commentary before the channels
    let so = peg::optional(peg::literal(" to=assistant"));
    let sc = peg::literal("commentary");
    let st = peg::token("<|channel|>");
    let stray = peg::optional(peg::chain([peg::ci(st), peg::ci(sc), peg::ci(so)]));
    let sam = peg::token("<|message|>");
    let saa = peg::literal("analysis");
    let sac = peg::token("<|channel|>");
    let start_analysis = peg::chain([peg::ci(stray), peg::ci(sac), peg::ci(saa), peg::ci(sam)]);
    if extract {
        let r = chat_peg::reasoning(content);
        peg::rule("analysis", peg::chain([peg::ci(start_analysis), peg::ci(r), peg::ci(end)]), false);
    } else {
        peg::rule("analysis", chat_peg::content(peg::chain([peg::ci(start_analysis), peg::ci(content), peg::ci(end)])), false);
    }
    let analysis = peg::ref("analysis");
    var preamble = -1;
    {
        let pc = chat_peg::content(content);
        let pm = peg::token("<|message|>");
        let pl = peg::literal("commentary");
        let pt = peg::token("<|channel|>");
        preamble = peg::rule("preamble", peg::chain([peg::ci(pt), peg::ci(pl), peg::ci(pm), peg::ci(pc), peg::ci(end)]), false);
    }
    var final_msg = -1;
    {
        let fc = chat_peg::content(content);
        let fm = peg::token("<|message|>");
        let fl = peg::literal("final");
        let ft = peg::token("<|channel|>");
        final_msg = peg::rule("final", peg::chain([peg::ci(stray), peg::ci(ft), peg::ci(fl), peg::ci(constraint), peg::ci(fm), peg::ci(fc)]), false);
    }
    // unsolicited tool calls (builtin functions) consumed
    let ul = peg::literal(" to=");
    let uo = peg::optional(channel);
    let unsolicited = peg::rule("unsolicited", peg::atomic(peg::chain([peg::ci(uo), peg::ci(ul), peg::ci(content), peg::ci(end)])), false);
    let any = peg::rule("any", peg::choice2(preamble, analysis), false);
    var root = -1;
    if rf {
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let rm = peg::token("<|message|>");
        let rl = peg::literal("final");
        let rt = peg::token("<|channel|>");
        let response_format = peg::rule("response-format", peg::chain([peg::ci(rt), peg::ci(rl), peg::ci(constraint), peg::ci(rm), peg::ci(c)]), false);
        let z = peg::zero_or_more(peg::seq2(start, analysis));
        root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(response_format)]);
    } else if tools && g.tool_choice != chat_render::ToolChoice.None {
        var in_role = peg::choice([]);
        var in_channel = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            let func_name = chat_peg::tool_name(peg::literal(name));
            let j = peg::json();
            let node = chat_peg::params_schema(func);
            let args = chat_peg::tool_args(peg::schema(j, str("tool-", i, "-schema"), node, false));
            // the recipient in the role header: <|start|>assistant to=functions.NAME<|channel|>...[constraint]<|message|>ARGS
            {
                let m = peg::token("<|message|>");
                let at = peg::atomic(peg::chain([peg::ci(func_name), peg::ci(channel), peg::ci(constraint), peg::ci(m)]));
                let r = peg::rule(str("tool-", i, "-in-role"), peg::seq2(at, args), false);
                in_role = peg::choice2(in_role, r);
            }
            // in the channel header: <|start|>assistant<|channel|>... to=functions.NAME[constraint]<|message|>ARGS
            {
                let m = peg::token("<|message|>");
                let at = peg::atomic(peg::chain([peg::ci(func_name), peg::ci(constraint), peg::ci(m)]));
                let r = peg::rule(str("tool-", i, "-in-channel"), peg::seq2(at, args), false);
                in_channel = peg::choice2(in_channel, r);
            }
        }
        // the recipient prefix is the trigger: the grammar constrains the name after it
        let to_functions = chat_peg::tool_open(peg::literal(" to=functions."));
        let t1 = peg::trigger_rule_sr("tool-call-in-role", peg::seq2(start_assistant, to_functions), in_role);
        let s2 = peg::seq2(peg::seq2(start_assistant, channel), to_functions);
        let t2 = peg::trigger_rule_sr("tool-call-in-channel", s2, in_channel);
        let tool_call = peg::choice([t1, t2]);
        if g.tool_choice == chat_render::ToolChoice.Required {
            let z = peg::zero_or_more(peg::seq2(start, any));
            root = peg::seq2(z, tool_call);
        } else {
            let ch = peg::choice2(tool_call, peg::seq2(start, final_msg));
            let z = peg::zero_or_more(peg::seq2(start, any));
            root = peg::seq2(z, ch);
        }
    } else {
        let ch = peg::choice2(final_msg, unsolicited);
        let z = peg::zero_or_more(peg::seq2(start, any));
        root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(ch)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        // the grammar scans for the triggers itself, so the sampler runs it from the first token
        build_grammar_as(false, !rf && g.tool_choice == chat_render::ToolChoice.Auto);
    }
}

fn init_llm_jp_harmony(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    harmony_common(t, g, gp);
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    peg::begin();
    // the space the tokenizer puts after special tokens (more than GBNF's space)
    let sp = peg::chars("[ ]", 0, -1);
    let channel_tag = peg::seq2(peg::literal("<|channel|>"), sp);
    // one space only: an intended leading space stays in the body
    let mo = peg::optional(peg::literal(" "));
    let message = peg::seq2(peg::literal("<|message|>"), mo);
    let sa = peg::literal("assistant");
    let ss = peg::literal("<|start|>");
    let start = peg::rule("start", peg::chain([peg::ci(ss), peg::ci(sp), peg::ci(sa)]), false);
    let end = peg::rule("end", peg::literal("<|end|>"), false);
    let content = peg::rule("message-content", peg::until("<|end|>"), false);
    let an = peg::literal("analysis");
    let co = peg::literal("commentary");
    let channel = peg::seq2(channel_tag, peg::choice2(co, an));
    let constrain_type = peg::chars("[A-Za-z0-9_-]", 1, -1);
    // optional(space() + optional(literal("<|constrain|>") + sp) + constrain_type)
    let cl = peg::literal("<|constrain|>");
    let co2 = peg::optional(peg::seq2(cl, sp));
    let cs = peg::space();
    let constraint = peg::optional(peg::chain([peg::ci(cs), peg::ci(co2), peg::ci(constrain_type)]));
    let al = peg::literal("analysis");
    let start_analysis = peg::chain([peg::ci(channel_tag), peg::ci(al), peg::ci(message)]);
    if extract {
        let r = chat_peg::reasoning(content);
        peg::rule("analysis", peg::chain([peg::ci(start_analysis), peg::ci(r), peg::ci(end)]), false);
    } else {
        peg::rule("analysis", chat_peg::content(peg::chain([peg::ci(start_analysis), peg::ci(content), peg::ci(end)])), false);
    }
    let analysis = peg::ref("analysis");
    let pc = chat_peg::content(content);
    let pl = peg::literal("commentary");
    let preamble = peg::rule("preamble", peg::chain([peg::ci(channel_tag), peg::ci(pl), peg::ci(message), peg::ci(pc), peg::ci(end)]), false);
    let fc = chat_peg::content(content);
    let fl = peg::literal("final");
    let final_msg = peg::rule("final", peg::chain([peg::ci(channel_tag), peg::ci(fl), peg::ci(message), peg::ci(fc)]), false);
    let any = peg::rule("any", peg::choice2(preamble, analysis), false);
    var root = -1;
    if rf {
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let l = peg::literal("final");
        let response_format = peg::rule("response-format", peg::chain([peg::ci(channel_tag), peg::ci(l), peg::ci(constraint), peg::ci(message), peg::ci(c)]), false);
        let z = peg::zero_or_more(peg::seq2(start, analysis));
        root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(response_format)]);
    } else if tools && g.tool_choice != chat_render::ToolChoice.None {
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            let tn = chat_peg::tool_name(peg::literal(name));
            let func_name = peg::seq2(peg::literal(" to=functions."), tn);
            let j = peg::json();
            let node = chat_peg::params_schema(func);
            let args = chat_peg::tool_args(peg::schema(j, str("tool-", i, "-schema"), node, false));
            let in_role = chat_peg::tool(peg::seq2(chat_peg::tool_open(peg::chain([peg::ci(func_name), peg::ci(channel), peg::ci(constraint), peg::ci(message)])), args));
            let in_channel = chat_peg::tool(peg::seq2(chat_peg::tool_open(peg::chain([peg::ci(channel), peg::ci(func_name), peg::ci(constraint), peg::ci(message)])), args));
            let r = peg::rule(str("tool-", i), peg::choice2(in_role, in_channel), false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        // parallel calls apart with <|end|>, all in the trigger rule
        var calls = tool_choice;
        if g.parallel_tool_calls {
            let z = peg::zero_or_more(peg::chain([peg::ci(end), peg::ci(start), peg::ci(tool_choice)]));
            calls = peg::seq2(tool_choice, z);
        }
        let tool_call = peg::trigger_rule("tool-call", calls);
        if g.tool_choice == chat_render::ToolChoice.Required {
            let z = peg::zero_or_more(peg::seq2(start, any));
            root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(tool_call)]);
        } else {
            let ch = peg::choice2(tool_call, final_msg);
            let z = peg::zero_or_more(peg::seq2(start, any));
            root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(ch)]);
        }
    } else {
        let z = peg::zero_or_more(peg::seq2(start, any));
        root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(final_msg)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!(rf || (tools && g.tool_choice == chat_render::ToolChoice.Required)));
        chat_render::add_trigger(chat_render::Trigger.Pattern, "^\\s+to$");
        chat_render::add_trigger(chat_render::Trigger.Pattern, "^<\\|channel\\|>\\s*(?:commentary|analysis)\\s+to=functions$");
        chat_render::add_trigger(chat_render::Trigger.Pattern, "<\\|start\\|>\\s*assistant(\\s+to)");
        chat_render::add_trigger(chat_render::Trigger.Pattern, "<\\|start\\|>\\s*assistant(<\\|channel\\|>\\s*(?:commentary|analysis)\\s+to)");
    }
}

//
// DeepSeek V3.2, V4, V4.1 (deepseek.cpp)
//

fn str_member(m: i64, key: const u8[:]) -> const u8[:] {
    let v = jinja::obj_get_name(m, key);
    return if v >= 0 && jinja::kind(v) == jinja::ValKind.String { jinja::sbytes(v) } else { "" };
}

// deepseek_v4_sort_tool_results: the tool results of a user block in the
// order of the calls they answer (by id), as V4 renders them.
fn deepseek_v4_sort_tool_results(arr: i64) {
    var order_ids: u8[>..] = [];        // the call ids, 0-separated, by index
    var have_order = false;
    var i = 0;
    let n = jinja::arr_len(arr);
    fn order_of(m: i64) -> i64 {
        let id = str_member(m, "tool_call_id");
        var start = 0;
        var k = 0;
        var found = 0;
        for j in order_ids.len {
            guard order_ids[j] == 0 else { continue; }
            if order_ids[start..j].len > 0 && order_ids[start..j] == id { found = k; }
            start = j + 1;
            k++;
        }
        return found;
    }
    while i < n {
        let msg = jinja::arr_at(arr, i);
        let role = str(role_of(msg));
        if role == "assistant" && has_tool_calls(msg) {
            order_ids.clear();
            have_order = false;
            let tcs = jinja::obj_get_name(msg, "tool_calls");
            // std::map from id to the call's index: the last call of an id wins
            for k in jinja::arr_len(tcs) {
                let id = str_member(jinja::arr_at(tcs, k), "id");
                if id.len > 0 { have_order = true; }
                order_ids.append(id);
                order_ids.push(0);
            }
            i++;
            continue;
        }
        if role != "user" && role != "tool" { i++; continue; }
        // a run of user and tool messages: one user block
        var positions: i64[>..] = [];
        var run_end = i;
        while run_end < n {
            let r = role_of(jinja::arr_at(arr, run_end));
            if r == "tool" { positions.push(run_end); } else if r != "user" { break; }
            run_end++;
        }
        if positions.len > 1 && have_order {
            var results: i64[>..] = [];
            for p in positions { results.push(jinja::arr_at(arr, p)); }
            stable_sort(results) { a, b => order_of(a) < order_of(b) };
            let base = jinja::vals[arr].a;
            for k in positions.len { jinja::items[base + positions[k]] = results[k]; }
        }
        i = run_end;
    }
}

fn init_deepseek_v3_2(t: chat_render::Template, g: chat_render::Gen) {
    let src = chat_render::source(t);
    // V4: the tool call block is "tool_calls", the results go in call order, and the
    // non-thinking generation prompt ends with a bare </think>
    let is_v4 = find(src, "function_calls") < 0;
    // V4.1: the DSML tag names have a leading space
    let is_v41 = is_v4 && find(src, "｜DSML｜ calls>") >= 0;
    var adjusted: u8[>..] = [];
    var tools_text: u8[>..] = [];
    var ok = false;
    fn adjust() {
        jinja::reset();
        let arr = jinja::from_json(g.messages, 0);
        if is_v4 {
            deepseek_v4_sort_tool_results(arr);
            chat_render::dump(adjusted, arr);
        }
        // V4.1 may declare the tools on a system message
        if is_v41 && !has_tools() {
            var first = true;
            for k in jinja::arr_len(arr) {
                let m = jinja::arr_at(arr, k);
                guard role_of(m) == "system" else { continue; }
                let mt = jinja::obj_get_name(m, "tools");
                guard mt >= 0 && jinja::kind(mt) == jinja::ValKind.Array else { continue; }
                if tools_text.len == 0 { tools_text.push('['); }
                for q in jinja::arr_len(mt) {
                    if !first { tools_text.push(','); }
                    first = false;
                    chat_render::dump(tools_text, jinja::arr_at(mt, q));
                }
            }
            if tools_text.len > 0 { tools_text.push(']'); }
        }
        ok = true;
    }
    exception::try<jinja::Fail>(adjust);
    if !ok { fail_render(); }
    if tools_text.len > 0 { tools_v = json_schema::json_value(tools_text); }
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    // more context: the response format, and V4.1's reasoning effort mapped
    var context: u8[>..] = [];
    if is_v4 && rf {
        context.append("{\"response_format\":");
        json_schema::json_dump(context, schema_v);
    }
    if is_v41 && g.extra_context.len > 0 {
        let ec = json_schema::json_value(g.extra_context);
        let re = chat_peg::jget(ec, "reasoning_effort");
        if re >= 0 && json_schema::json_kind(re) == json_schema::JsonKind.String {
            let effort = json_schema::json_str(re);
            if effort == "minimal" || effort == "xhigh" || effort == "medium" {
                context.append(if context.len == 0 { "{" } else { "," });
                context.append("\"reasoning_effort\":");
                context.append(if effort == "minimal" { "\"low\"" } else if effort == "xhigh" { "\"max\"" } else { "null" });
            }
        }
    }
    if context.len > 0 { context.push('}'); }
    let DSML = "｜DSML｜";
    let THINK_START = "<think>";
    let THINK_END = "</think>";
    let TAG_SP = if is_v41 { " " } else { "" };
    let TC_BLOCK = if is_v41 { "calls" } else if is_v4 { "tool_calls" } else { "function_calls" };
    let FC_START = str("<", DSML, TAG_SP, TC_BLOCK, ">");
    let FC_END = str("</", DSML, TAG_SP, TC_BLOCK, ">");
    let INVOKE_START = str("<", DSML, TAG_SP, "invoke");
    let INVOKE_END = str("</", DSML, TAG_SP, "invoke>");
    let PARAM_START = str("<", DSML, TAG_SP, "parameter");
    let PARAM_END = str("</", DSML, TAG_SP, "parameter>");
    let GEN_PROMPT = "<｜Assistant｜>";
    let TC_SEPARATOR = "\n\n";
    chat_render::add_delim(chat_render::Role.Assistant, GEN_PROMPT);
    chat_render::add_delim(chat_render::Role.User, "<｜User｜>");
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { has_messages: is_v4, messages: adjusted, context: context, .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append(THINK_START);
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    chat_render::list_push(chat_render::thinking_ends, FC_START);
    preserve(DSML);
    preserve(THINK_START);
    preserve(THINK_END);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(GEN_PROMPT);
        if is_v4 && g.continue_reasoning.len == 0 {
            gp.append(THINK_END);
            if g.continue_final_message == chat_render::Continue.Content { gp.append(g.continue_content); }
        } else {
            gp.append(THINK_START);
            gp.append(g.continue_reasoning);
            if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(g.continue_content); }
        }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let require_tools = g.tool_choice == chat_render::ToolChoice.Required;
    let has_tool_calls = tools && g.tool_choice != chat_render::ToolChoice.None;
    peg::begin();
    let generation_prompt = peg::literal(GEN_PROMPT);
    let end = peg::end();
    // the tool call section first: the reasoning may need it
    var tool_choice = peg::choice([]);
    if has_tool_calls {
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            var required: i64[>..] = [];
            var optional: i64[>..] = [];
            let root_node = chat_peg::params_schema(func);
            for k in json_schema::prop_count(root_node) {
                let pname = str(json_schema::prop_name(root_node, k));
                let pnode = json_schema::prop_node(root_node, k);
                let is_string = json_schema::may_be_string(pnode);
                let close = chat_peg::tool_arg_close(peg::literal(PARAM_END));
                var value = -1;
                if is_string {
                    value = chat_peg::tool_arg_string_value(peg::until(PARAM_END));
                } else {
                    let j = peg::json();
                    value = chat_peg::tool_arg_json_value(peg::schema(j, str("tool-", i, "-arg-", k, "-schema"), pnode, false));
                }
                let l2 = peg::literal(str("\" string=\"", if is_string { "true" } else { "false" }, "\">"));
                let tan = chat_peg::tool_arg_name(peg::literal(pname));
                let l1 = peg::literal(str(PARAM_START, " name=\""));
                let open = chat_peg::tool_arg_open(peg::chain([peg::ci(l1), peg::ci(tan), peg::ci(l2)]));
                let arg = chat_peg::tool_arg(peg::chain([peg::ci(open), peg::ci(value), peg::ci(close)]));
                let named = peg::rule(str("tool-", i, "-arg-", k), arg, false);
                if json_schema::prop_required(root_node, k) { required.push(named); } else { optional.push(named); }
            }
            var args_seq = peg::eps();
            for r, k in required {
                if k > 0 { let s = peg::space(); args_seq = peg::seq2(args_seq, s); }
                args_seq = peg::seq2(args_seq, r);
            }
            if optional.len > 0 {
                var any_opt = peg::choice([]);
                for o in optional { any_opt = peg::choice2(any_opt, o); }
                let s = peg::space();
                let rep = peg::repeat(peg::seq2(s, any_opt), 0, -1);
                args_seq = peg::seq2(args_seq, rep);
            }
            // tool(tool_open(INVOKE_START + " name=\"" + tool_name(name) + "\">\n") + body + space() + tool_close(INVOKE_END))
            let tc = chat_peg::tool_close(peg::literal(INVOKE_END));
            let s = peg::space();
            let l2 = peg::literal("\">\n");
            let tn = chat_peg::tool_name(peg::literal(name));
            let l1 = peg::literal(str(INVOKE_START, " name=\""));
            let open = chat_peg::tool_open(peg::chain([peg::ci(l1), peg::ci(tn), peg::ci(l2)]));
            let fp = chat_peg::tool(peg::chain([peg::ci(open), peg::ci(args_seq), peg::ci(s), peg::ci(tc)]));
            let r = peg::rule(str("tool-", i), fp, false);
            tool_choice = peg::choice2(tool_choice, r);
        }
    }
    var tool_calls = peg::eps();
    if g.parallel_tool_calls {
        let l2 = peg::literal(FC_END);
        let s2 = peg::space();
        let s3 = peg::space();
        let z = peg::zero_or_more(peg::seq2(s3, tool_choice));
        let s1 = peg::space();
        let l1 = peg::literal(FC_START);
        tool_calls = peg::trigger_rule("tool-call", peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(tool_choice), peg::ci(z), peg::ci(s2), peg::ci(l2)]));
    } else {
        let l2 = peg::literal(FC_END);
        let s2 = peg::space();
        let s1 = peg::space();
        let l1 = peg::literal(FC_START);
        tool_calls = peg::trigger_rule("tool-call", peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(tool_choice), peg::ci(s2), peg::ci(l2)]));
    }
    var reasoning = peg::eps();
    var reasoning_with_tc = peg::eps();
    let obligatory = tool_calls;
    var allow_reasoning_with_tc = false;
    if !require_tools { tool_calls = peg::optional(tool_calls); }
    if extract && g.enable_thinking {
        if is_v41 {
            // V4.1 renders a continuation without reasoning as "<｜Assistant｜></think>"
            let te = peg::literal(THINK_END);
            let r = chat_peg::reasoning(peg::until(THINK_END));
            let x = peg::chain([peg::cs(THINK_START), peg::ci(r), peg::cs(THINK_END)]);
            reasoning = peg::optional(peg::choice2(x, te));
        } else {
            let r = chat_peg::reasoning(peg::until(THINK_END));
            reasoning = peg::optional(peg::chain([peg::cs(THINK_START), peg::ci(r), peg::cs(THINK_END)]));
        }
        // THINK_START + reasoning(until_one_of(...)) + space() + obligatory
        let s = peg::space();
        let sep_fc = str(TC_SEPARATOR, FC_START);
        var ends: const u8[:][>..] = [];
        ends.push(sep_fc);
        ends.push(FC_START);
        ends.push(THINK_END);
        let r = chat_peg::reasoning(peg::until_one_of(ends));
        reasoning_with_tc = peg::chain([peg::cs(THINK_START), peg::ci(r), peg::ci(s), peg::ci(obligatory)]);
        allow_reasoning_with_tc = true;
    } else if extract {
        // thinking off: the empty <think></think> (V3.2) or bare </think> (V4) of the generation prompt
        if is_v4 {
            reasoning = peg::optional(peg::literal(THINK_END));
        } else {
            let l2 = peg::literal(THINK_END);
            let u = peg::until(THINK_END);
            let l1 = peg::literal(THINK_START);
            reasoning = peg::optional(peg::chain([peg::ci(l1), peg::ci(u), peg::ci(l2)]));
        }
    }
    var root = -1;
    if rf {
        let l2 = peg::literal("```");
        let s2 = peg::space();
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let s1 = peg::space();
        let l1 = peg::literal("```json");
        let response_format = peg::rule("response-format", peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(c), peg::ci(s2), peg::ci(l2)]), false);
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(response_format), peg::ci(end)]);
    } else if !has_tool_calls {
        let c = chat_peg::content(peg::rest());
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c), peg::ci(end)]);
    } else {
        // negate(THINK_START) + content(until_one_of(...)) + space()
        let s = peg::space();
        let sep_fc = str(TC_SEPARATOR, FC_START);
        var ends: const u8[:][>..] = [];
        ends.push(sep_fc);
        ends.push(FC_START);
        let c = chat_peg::content(peg::until_one_of(ends));
        let n = peg::negate(peg::literal(THINK_START));
        let before = peg::chain([peg::ci(n), peg::ci(c), peg::ci(s)]);
        if allow_reasoning_with_tc {
            let y = peg::chain([peg::ci(reasoning), peg::ci(before), peg::ci(tool_calls)]);
            let ch = peg::choice2(reasoning_with_tc, y);
            root = peg::chain([peg::ci(generation_prompt), peg::ci(ch), peg::ci(end)]);
        } else {
            root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(before), peg::ci(tool_calls), peg::ci(end)]);
        }
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!rf && tools && !require_tools);
        chat_render::add_trigger(chat_render::Trigger.Word, FC_START);
    }
}

//
// Ling 3.0, Bailing V3 (ling3.cpp)
//

fn last_index(s: const u8[:], needle: const u8[:]) -> i64 {
    var pos = -1;
    var i = 0;
    while i + needle.len <= s.len { if s[i..i + needle.len] == needle { pos = i; } i++; }
    return pos;
}

fn init_ling3(t: chat_render::Template, g: chat_render::Gen) {
    let ROLE = "<role>ASSISTANT</role>";
    let THINK_START = "<think>";
    let THINK_END = "</think>";
    let CALL_START = "<tool_call>";
    let CALL_END = "</tool_call>";
    let ARG_KEY = "<arg_key>";
    let ARG_KEY_END = "</arg_key>";
    let ARG_VAL = "<arg_value>";
    let ROLE_END = "<|role_end|>";
    let ARG_VAL_END = "</arg_value>";
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    for tk in [THINK_START, THINK_END, CALL_START, CALL_END, ARG_KEY, ARG_KEY_END, ARG_VAL, ARG_VAL_END, ROLE_END] { preserve(tk); }
    chat_render::thinking_start.append(THINK_START);
    // a call may come before the think block is closed
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    chat_render::list_push(chat_render::thinking_ends, CALL_START);
    chat_render::add_delim(chat_render::Role.Assistant, "<role>ASSISTANT</role>");
    chat_render::add_delim(chat_render::Role.User, "<role>HUMAN</role>");
    chat_render::add_delim(chat_render::Role.Tool, "<role>OBSERVATION</role>");
    chat_render::add_delim(chat_render::Role.System, "<role>SYSTEM</role>");
    // the model may spell the end-of-turn token out as text
    chat_render::list_push(chat_render::additional_stops, ROLE_END);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(ROLE);
        gp.push(10);
        gp.append(THINK_START);
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    // the generation prompt opens the think block when thinking is on
    var think_open = false;
    if chat_render::has_continuation(g) {
        think_open = g.continue_final_message != chat_render::Continue.Content;
    } else {
        let last_open = last_index(gp, THINK_START);
        let last_close = last_index(gp, THINK_END);
        think_open = last_open >= 0 && (last_close < 0 || last_open > last_close);
    }
    let tools = has_tools();
    let rf = has_response_format();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    peg::begin();
    let end = peg::end();
    let oo = peg::optional(peg::space());
    let opener = peg::optional(peg::seq2(peg::literal(ROLE), oo));
    let body_end = if think_open { peg::until_one_of([THINK_END, CALL_START]) } else { peg::until_one_of([THINK_END]) };
    let think_body = if extract { chat_peg::reasoning(body_end) } else { chat_peg::content(body_end) };
    let ro2 = peg::optional(peg::literal(THINK_END));
    let ro1 = peg::optional(peg::literal(THINK_START));
    let reasoning = peg::optional(peg::chain([peg::ci(ro1), peg::ci(think_body), peg::ci(ro2)]));
    let content = peg::optional(chat_peg::content(peg::until_one_of([CALL_START])));
    let to2 = peg::optional(peg::literal(ROLE_END));
    let to1 = peg::optional(chat_peg::content(peg::until(ROLE_END)));
    let tail = peg::seq2(to1, to2);
    var root = -1;
    if rf {
        // the think block closes before the JSON
        let l2 = peg::literal(THINK_END);
        let l1 = peg::literal(THINK_START);
        let closed = peg::chain([peg::ci(l1), peg::ci(think_body), peg::ci(l2)]);
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let response_format = chat_peg::content(peg::schema(j, "response-format", node, false));
        let x = peg::spaced(closed, response_format);
        root = peg::chain([peg::ci(opener), peg::ci(x), peg::ci(end)]);
    } else if !tools || g.tool_choice == chat_render::ToolChoice.None {
        root = peg::chain([peg::ci(opener), peg::ci(reasoning), peg::ci(tail), peg::ci(end)]);
    } else {
        var tool_choices = peg::choice([]);
        let arg_close = chat_peg::tool_arg_close(peg::literal(ARG_VAL_END));
        let sv = chat_peg::tool_arg_string_value(peg::until(ARG_VAL_END));
        let arg_string = peg::rule("ling3-arg-string", peg::seq2(sv, arg_close), false);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            var required_args: i64[>..] = [];
            var optional_args: i64[>..] = [];
            let root_node = chat_peg::params_schema(func);
            for k in json_schema::prop_count(root_node) {
                let rule_name = str("ling3-arg-", i, "-", k);
                let pname = str(json_schema::prop_name(root_node, k));
                let pnode = json_schema::prop_node(root_node, k);
                let types = json_schema::value_types(pnode);
                let string_bit = 1 << json_schema::TYPE_STRING;
                // strings are raw text up to the closing tag, the rest JSON
                var arg_value = peg::eps();
                if (types & string_bit) == 0 {
                    let j = peg::json();
                    let jv = chat_peg::tool_arg_json_value(peg::schema(j, str(rule_name, "-schema"), pnode, false));
                    arg_value = peg::seq2(jv, arg_close);
                } else if types == string_bit {
                    arg_value = arg_string;
                } else {
                    let j = peg::json();
                    let jv = chat_peg::tool_arg_json_value(peg::schema(j, str(rule_name, "-schema"), pnode, false));
                    let at = peg::atomic(peg::seq2(jv, arg_close));
                    arg_value = peg::gbnf(peg::choice2(at, arg_string), "ling3-arg-string");
                }
                // optional(space()) + tool_arg(tool_arg_open(ARG_KEY + tool_arg_name(name) + ARG_KEY_END) + optional(space()) + ARG_VAL + value)
                let lav = peg::literal(ARG_VAL);
                let o2 = peg::optional(peg::space());
                let lake = peg::literal(ARG_KEY_END);
                let tan = chat_peg::tool_arg_name(peg::literal(pname));
                let lak = peg::literal(ARG_KEY);
                let open = chat_peg::tool_arg_open(peg::chain([peg::ci(lak), peg::ci(tan), peg::ci(lake)]));
                let ta = chat_peg::tool_arg(peg::chain([peg::ci(open), peg::ci(o2), peg::ci(lav), peg::ci(arg_value)]));
                let o = peg::optional(peg::space());
                let arg = peg::rule(rule_name, peg::seq2(o, ta), false);
                if json_schema::prop_required(root_node, k) { required_args.push(arg); } else { optional_args.push(arg); }
            }
            var args = chat_peg::permute(str("ling3-", i, "-args"), required_args);
            if optional_args.len > 0 { args = peg::seq2(args, peg::zero_or_more(peg::choice(optional_args))); }
            // tool(tool_open(CALL_START + tool_name(name) + optional(space())) + tool_args(args) + tool_close(optional(space()) + CALL_END))
            let lce = peg::literal(CALL_END);
            let co = peg::optional(peg::space());
            let tc = chat_peg::tool_close(peg::seq2(co, lce));
            let ta = chat_peg::tool_args(args);
            let no = peg::optional(peg::space());
            let tn = chat_peg::tool_name(peg::literal(name));
            let lcs = peg::literal(CALL_START);
            let open = chat_peg::tool_open(peg::chain([peg::ci(lcs), peg::ci(tn), peg::ci(no)]));
            let call = chat_peg::tool(peg::chain([peg::ci(open), peg::ci(ta), peg::ci(tc)]));
            let r = peg::rule(str("ling3-tool-", i), call, false);
            tool_choices = peg::choice2(tool_choices, r);
        }
        var calls = tool_choices;
        if g.parallel_tool_calls {
            let s = peg::space();
            let z = peg::zero_or_more(peg::seq2(s, tool_choices));
            calls = peg::seq2(tool_choices, z);
        }
        let so2 = peg::optional(peg::literal(ROLE_END));
        let so1 = peg::optional(chat_peg::content(peg::until(ROLE_END)));
        let s = peg::space();
        let section = peg::trigger_rule("ling3-tool-call", peg::chain([peg::ci(calls), peg::ci(s), peg::ci(so1), peg::ci(so2)]));
        let tools_p = if g.tool_choice == chat_render::ToolChoice.Required { section } else { peg::optional(section) };
        root = peg::chain([peg::ci(opener), peg::ci(reasoning), peg::ci(content), peg::ci(tools_p), peg::ci(tail), peg::ci(end)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!rf && g.tool_choice != chat_render::ToolChoice.Required);
        chat_render::add_trigger(chat_render::Trigger.Word, CALL_START);
    }
}

//
// K2 Horizon (k2-horizon.cpp)
//

// optional(THINK_START + space() + through(body, think_end))
// think_start, the body, and think_end or, only peeked as the tool call rule
// takes it, the start of the tool calls
fn k2h_think_block(think_start: const u8[:], body: i64, think_end: i64) -> i64 {
    let section = peg::literal("<ifm|tool_calls>");
    let close = peg::choice2(think_end, peg::peek(section));
    let s = peg::space();
    return peg::optional(peg::chain([peg::cs(think_start), peg::ci(s), peg::ci(body), peg::ci(close)]));
}

fn init_k2_horizon(t: chat_render::Template, g: chat_render::Gen) {
    // the template wants a thinking field on every assistant message
    var adjusted: u8[>..] = [];
    var ok = false;
    fn adjust() {
        jinja::reset();
        let arr = jinja::from_json(g.messages, 0);
        for i in jinja::arr_len(arr) {
            let m = jinja::arr_at(arr, i);
            if role_of(m) == "assistant" && jinja::obj_get_name(m, "reasoning_content") < 0 {
                jinja::obj_set_name(m, "reasoning_content", jinja::mk_str("", 0));
            }
        }
        chat_render::dump(adjusted, arr);
        ok = true;
    }
    exception::try<jinja::Fail>(adjust);
    if !ok { fail_render(); }
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { has_messages: true, messages: adjusted, .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    let effort = context_string_quiet(g, "reasoning_effort", "high");
    let call_format = context_string_quiet(g, "tool_call_format", "xml");
    // templates that know enable_thinking turn it off with an empty <ifm|think></ifm|think>
    let thinking_off = !g.enable_thinking && find(chat_render::source(t), "enable_thinking") >= 0;
    let think = if thinking_off { "ifm|think" } else if effort == "medium" { "ifm|think_fast" } else if effort == "low" { "ifm|think_faster" } else { "ifm|think" };
    let GEN_PREFIX = "<|ifm|im_start|>assistant\n";
    let THINK_START = str("<", think, ">");
    let THINK_END = str("</", think, ">");
    let SECTION_START = "<ifm|tool_calls>";
    let SECTION_END = "</ifm|tool_calls>";
    let CALL_START = "<ifm|tool_call>";
    let CALL_END = "</ifm|tool_call>";
    let ARG_KEY = "<ifm|arg_key>";
    let ARG_KEY_END = "</ifm|arg_key>";
    let ARG_TYPE = "<ifm|arg_type>";
    let ARG_TYPE_END = "</ifm|arg_type>";
    let ARG_VAL = "<ifm|arg_value>";
    let ARG_VAL_END = "</ifm|arg_value>";
    chat_render::thinking_start.append(THINK_START);
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    // the models sometimes close medium and low reasoning with the generic </ifm|think>
    let generic_end = think != "ifm|think";
    if generic_end { chat_render::list_push(chat_render::thinking_ends, "</ifm|think>"); }
    preserve(THINK_END);
    if generic_end { preserve("</ifm|think>"); }
    preserve(THINK_START);
    for tk in [SECTION_START, SECTION_END, CALL_START, CALL_END, ARG_KEY, ARG_KEY_END, ARG_TYPE, ARG_TYPE_END, ARG_VAL, ARG_VAL_END] { preserve(tk); }
    chat_render::add_delim(chat_render::Role.Assistant, "<|ifm|im_start|>assistant");
    chat_render::add_delim(chat_render::Role.User, "<|ifm|im_start|>user");
    chat_render::add_delim(chat_render::Role.Tool, "<|ifm|im_start|>tool");
    chat_render::add_delim(chat_render::Role.System, "<|ifm|im_start|>system");
    let tools = has_tools();
    let rf = has_response_format();
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    // a tool call may start before the thought is closed: the real closers stay first, the budget sampler forces them
    chat_render::list_push(chat_render::thinking_ends, SECTION_START);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(GEN_PREFIX);
        gp.append(THINK_START);
        gp.push(10);
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    var ends: const u8[:][>..] = [];
    ends.push(THINK_END);
    if generic_end { ends.push("</ifm|think>"); }
    peg::begin();
    let generation_prompt = peg::literal(GEN_PREFIX);
    var think_end = peg::choice([]);
    for e in ends { think_end = peg::choice2(think_end, peg::literal(e)); }
    ends.push(SECTION_START);
    let think_body = peg::until_one_of(ends);
    var reasoning = -1;
    if extract {
        let r = chat_peg::reasoning(think_body);
        reasoning = k2h_think_block(THINK_START, r, think_end);
    } else {
        reasoning = peg::eps();
    }
    var root = -1;
    if rf {
        // the answer is bare JSON: the think block goes even when not extracted
        let thoughts = if extract { reasoning } else { k2h_think_block(THINK_START, think_body, think_end) };
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format", node, false));
        root = peg::seq2(generation_prompt, peg::spaced(thoughts, c));
    } else if !tools || g.tool_choice == chat_render::ToolChoice.None {
        let c = chat_peg::content(peg::rest());
        root = peg::seq2(generation_prompt, peg::spaced(reasoning, c));
    } else {
        var tool_choice = peg::choice([]);
        if call_format == "json" {
            tool_choice = chat_peg::standard_json_tools(CALL_START, CALL_END, tools_v, false, true, "", "", false, false, "", "", [], false);
        } else {
            let arg_close = chat_peg::tool_arg_close(peg::literal(ARG_VAL_END));
            let sv = chat_peg::tool_arg_string_value(peg::until(ARG_VAL_END));
            let arg_string = peg::rule("xml-arg-string", peg::through(sv, arg_close), false);
            // the models leave out <ifm|arg_type> even when asked for xml_typed
            var arg_type = -1;
            if call_format == "xml_typed" {
                let s = peg::space();
                let u = peg::until(ARG_TYPE_END);
                arg_type = peg::optional(peg::chain([peg::cs(ARG_TYPE), peg::ci(u), peg::cs(ARG_TYPE_END), peg::ci(s)]));
            } else {
                arg_type = peg::eps();
            }
            for i in json_schema::json_len(tools_v) {
                let func = function_of(i);
                guard func >= 0 else { continue; }
                let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
                var required_args: i64[>..] = [];
                var optional_args: i64[>..] = [];
                let root_node = chat_peg::params_schema(func);
                for k in json_schema::prop_count(root_node) {
                    let rule_name = str("tool-", i, "-arg-", k);
                    let pname = str(json_schema::prop_name(root_node, k));
                    let pnode = json_schema::prop_node(root_node, k);
                    let types = json_schema::value_types(pnode);
                    let string_bit = 1 << json_schema::TYPE_STRING;
                    var arg_value = arg_string;
                    if (types & string_bit) == 0 {
                        let j = peg::json();
                        let jv = chat_peg::tool_arg_json_value(peg::schema(j, str(rule_name, "-schema"), pnode, false));
                        arg_value = peg::seq2(jv, arg_close);
                    }
                    if (types & string_bit) != 0 && types != string_bit {
                        // the string alternative takes any text: only the parser needs the JSON ones
                        var json_value = peg::choice([]);
                        if (types & (1 << json_schema::TYPE_OBJECT)) != 0 { json_value = peg::choice2(json_value, peg::json_object()); }
                        if (types & (1 << json_schema::TYPE_ARRAY)) != 0 { json_value = peg::choice2(json_value, peg::json_array()); }
                        if (types & ((1 << json_schema::TYPE_NUMBER) | (1 << json_schema::TYPE_INTEGER))) != 0 { json_value = peg::choice2(json_value, peg::json_number()); }
                        if (types & (1 << json_schema::TYPE_BOOLEAN)) != 0 { json_value = peg::choice2(json_value, peg::json_bool()); }
                        if (types & (1 << json_schema::TYPE_NULL)) != 0 { json_value = peg::choice2(json_value, peg::json_null()); }
                        let at = peg::atomic(peg::seq2(chat_peg::tool_arg_json_value(json_value), arg_close));
                        arg_value = peg::gbnf(peg::choice2(at, arg_string), "xml-arg-string");
                    }
                    // space() + tool_arg(tool_arg_open(ARG_KEY + tool_arg_name(name) + ARG_KEY_END) << (arg_type + ARG_VAL + arg_value))
                    let tan = chat_peg::tool_arg_name(peg::literal(pname));
                    let open = chat_peg::tool_arg_open(peg::chain([peg::cs(ARG_KEY), peg::ci(tan), peg::cs(ARG_KEY_END)]));
                    let y = peg::chain([peg::ci(arg_type), peg::cs(ARG_VAL), peg::ci(arg_value)]);
                    let ta = chat_peg::tool_arg(peg::spaced(open, y));
                    let s = peg::space();
                    let arg = peg::seq2(s, ta);
                    let r = peg::rule(rule_name, arg, false);
                    if json_schema::prop_required(root_node, k) { required_args.push(r); } else { optional_args.push(r); }
                }
                var args = chat_peg::permute(str("tool-", i, "-args"), required_args);
                if optional_args.len > 0 { args = peg::seq2(args, peg::zero_or_more(peg::choice(optional_args))); }
                // tool((tool_open(CALL_START + tool_name(name) + "\n") + tool_args(args)) << tool_close(CALL_END))
                let ta = chat_peg::tool_args(args);
                let tn = chat_peg::tool_name(peg::literal(name));
                let open = chat_peg::tool_open(peg::chain([peg::cs(CALL_START), peg::ci(tn), peg::cs("\n")]));
                let x = peg::seq2(open, ta);
                let tc = chat_peg::tool_close(peg::literal(CALL_END));
                let r = peg::rule(str("tool-", i), chat_peg::tool(peg::spaced(x, tc)), false);
                tool_choice = peg::choice2(tool_choice, r);
            }
        }
        let required = g.tool_choice == chat_render::ToolChoice.Required;
        var calls = tool_choice;
        if g.parallel_tool_calls {
            let s = peg::space();
            let z = peg::zero_or_more(peg::seq2(s, tool_choice));
            calls = peg::seq2(tool_choice, z);
        }
        // SECTION_START << calls << SECTION_END
        let ls = peg::literal(SECTION_START);
        let a = peg::spaced(ls, calls);
        let le = peg::literal(SECTION_END);
        let tool_calls = peg::trigger_rule("tool-calls", peg::repeat(peg::spaced(a, le), if required { 1 } else { 0 }, 1));
        // the thinking stays inline when a required call skips the content parser
        if required && !extract { reasoning = chat_peg::content(k2h_think_block(THINK_START, think_body, think_end)); }
        // a required call comes right after the reasoning
        let content = if required { peg::eps() } else { chat_peg::content(peg::until(SECTION_START)) };
        let b = peg::spaced(reasoning, content);
        root = peg::seq2(generation_prompt, peg::spaced(b, tool_calls));
    }
    chat_render::parser = peg::build(root);
    if include {
        let lazy = !(rf || g.tool_choice == chat_render::ToolChoice.Required);
        build_grammar(lazy);
        if lazy { chat_render::add_trigger(chat_render::Trigger.Word, SECTION_START); }
    }
}

// extra_context.value(key, def), quietly
fn context_string_quiet(g: chat_render::Gen, key: const u8[:], def: const u8[:]) -> u8[>..] {
    if g.extra_context.len == 0 { return str(def); }
    let v = json_schema::json_value(g.extra_context);
    let x = chat_peg::jget(v, key);
    if x >= 0 && json_schema::json_kind(x) == json_schema::JsonKind.String { return str(json_schema::json_str(x)); }
    return str(def);
}

//
// MiniMax M3 (minimax-m3.cpp), and its mapper
//

let MM3_NS = "]<]minimax[>[";
let TOOL_ARG_OBJECT = "tool-arg-object";
let TOOL_ARG_ARRAY = "tool-arg-array";
let TOOL_ARG_ITEM = "tool-arg-item";

// The names the recursion builds, as ranges of mm_names (a name made for a
// call is dropped when it returns), and the lists it builds, on mm_build.
struct R2 { at: i64, len: i64 }
var mm_names: u8[>..<] = [];
var mm_build: i64[>..<] = [];

fn mmn(r: R2) -> const u8[:] { mm_names[r.at..r.at + r.len] }

// until and ac of a name, copied out of mm_names first
fn mm_until(r: R2) -> i64 { let c = str(mmn(r)); return peg::until(c); }

fn mm_text(b: const u8[:]) -> R2 {
    let at0 = mm_names.len;
    for c in b { mm_names.push(c); }
    return R2 { at: at0, len: b.len };
}

// name + sep + k, or name + suffix (k < 0)
fn mm_name(name: R2, sep: const u8[:], k: i64) -> R2 {
    let at0 = mm_names.len;
    for i in name.len { mm_names.push(mm_names[name.at + i]); }
    for c in sep { mm_names.push(c); }
    if k >= 0 {
        var digits: u8[>..] = [];
        format(digits, k);
        for c in digits { mm_names.push(c); }
    }
    return R2 { at: at0, len: mm_names.len - at0 };
}

// The argument value of schema node n, its close tag close: the template
// writes values out in XML, recursively (value_of).
recursive fn mm3_value_of(n: i64, name: R2, close: R2) -> i64 {
    let close_tag = chat_peg::tool_arg_close(peg::literal(mmn(close)));
    // a string takes anything: a union with a string in it is a string
    if json_schema::may_be_string(n) {
        let sv = chat_peg::tool_arg_string_value(mm_until(close));
        return peg::through(sv, close_tag);
    }
    let kind = json_schema::node_kind(n);
    if kind == json_schema::Kind.AnyOf {
        let mark = mm_build.len;
        for k in json_schema::anyof_count(n) {
            let nm0 = mm_names.len;
            let alt_name = mm_name(name, "-", k);
            let alt = mm3_value_of(json_schema::anyof_child(n, k), alt_name, close);
            mm_names.resize(nm0);
            mm_build.push(alt);
        }
        let r = peg::choice(mm_build[mark..]);
        mm_build.resize(mark);
        return r;
    }
    if kind == json_schema::Kind.Object && json_schema::prop_count(n) > 0 {
        // tag(OBJECT, members) + space() + close_tag
        let s = peg::space();
        let members = mm3_members_of(n, name);
        let tg = peg::tag(TOOL_ARG_OBJECT, members);
        return peg::chain([peg::ci(tg), peg::ci(s), peg::ci(close_tag)]);
    }
    if kind == json_schema::Kind.Array {
        let nm0 = mm_names.len;
        let item_close = mm_text(str(MM3_NS, "</item>"));
        let item_name = mm_name(name, "-item", -1);
        let v = mm3_value_of(json_schema::array_items(n), item_name, item_close);
        mm_names.resize(nm0);
        let l = peg::literal(str(MM3_NS, "<item>"));
        let item = peg::rule(str(mmn(name), "-item"), peg::tag(TOOL_ARG_ITEM, peg::seq2(l, v)), false);
        // tag(ARRAY, repeat(space() + item, 0, -1)) + space() + close_tag
        let s2 = peg::space();
        let s1 = peg::space();
        let ta = peg::tag(TOOL_ARG_ARRAY, peg::repeat(peg::seq2(s1, item), 0, -1));
        return peg::chain([peg::ci(ta), peg::ci(s2), peg::ci(close_tag)]);
    }
    let j = peg::json();
    let jv = chat_peg::tool_arg_json_value(peg::schema(j, str(mmn(name), "-schema"), n, false));
    return peg::seq2(jv, close_tag);
}

// element_of: <NS<tag>>value
recursive fn mm3_element_of(tag: R2, n: i64, name: R2) -> i64 {
    let nm0 = mm_names.len;
    let close = mm_text(str(MM3_NS, "</", mmn(tag), ">"));
    let v = mm3_value_of(n, name, close);
    mm_names.resize(nm0);
    let l2 = peg::literal(">");
    let tan = chat_peg::tool_arg_name(peg::literal(mmn(tag)));
    let l1 = peg::literal(str(MM3_NS, "<"));
    let open = chat_peg::tool_arg_open(peg::chain([peg::ci(l1), peg::ci(tan), peg::ci(l2)]));
    return peg::rule(mmn(name), chat_peg::tool_arg(peg::seq2(open, v)), false);
}

// members_of: the required properties in order, then the optional ones in any order and number.
recursive fn mm3_members_of(n: i64, prefix: R2) -> i64 {
    // (element, required) pairs
    let mark = mm_build.len;
    for k in json_schema::prop_count(n) {
        let nm0 = mm_names.len;
        let pname = mm_text(json_schema::prop_name(n, k));
        let el_name = mm_name(prefix, "-", k);
        let element = mm3_element_of(pname, json_schema::prop_node(n, k), el_name);
        mm_names.resize(nm0);
        mm_build.push(element);
        mm_build.push(if json_schema::prop_required(n, k) { 1 } else { 0 });
    }
    var members = peg::eps();
    var first = true;
    var k = mark;
    while k < mm_build.len {
        if mm_build[k + 1] == 1 {
            if !first { let s = peg::space(); members = peg::seq2(members, s); }
            first = false;
            members = peg::seq2(members, mm_build[k]);
        }
        k += 2;
    }
    var any_optional = -1;
    k = mark;
    while k < mm_build.len {
        if mm_build[k + 1] == 0 {
            if any_optional < 0 { any_optional = peg::choice([]); }
            any_optional = peg::choice2(any_optional, mm_build[k]);
        }
        k += 2;
    }
    mm_build.resize(mark);
    if any_optional >= 0 {
        let s = peg::space();
        let rep = peg::repeat(peg::seq2(s, any_optional), 0, -1);
        members = peg::seq2(members, rep);
    }
    return members;
}

fn init_minimax_m3(t: chat_render::Template, g: chat_render::Gen) {
    let THINK_START = "<mm:think>";
    let THINK_END = "</mm:think>";
    let FC_START = str(MM3_NS, "<tool_call>");
    let FC_END = str(MM3_NS, "</tool_call>");
    let INVOKE_END = str(MM3_NS, "</invoke>");
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegMinimaxM3;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append(THINK_START);
    chat_render::list_push(chat_render::thinking_ends, THINK_END);
    for tk in [MM3_NS, "<tool_call>", "</tool_call>", THINK_START, THINK_END] { preserve(tk); }
    chat_render::add_delim(chat_render::Role.Assistant, "]~b]ai");
    chat_render::add_delim(chat_render::Role.User, "]~b]user");
    chat_render::add_delim(chat_render::Role.Tool, "]~b]tool");
    chat_render::add_delim(chat_render::Role.System, "]~b]developer");
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    let GEN_PROMPT = str(gp);
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append(GEN_PROMPT);
        gp.append(THINK_START);
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content { gp.append(THINK_END); gp.append(g.continue_content); }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    peg::begin();
    let generation_prompt = chat_peg::prefix(GEN_PROMPT, THINK_START);
    let end = peg::end();
    var reasoning = peg::eps();
    if extract {
        var think_block = -1;
        if g.enable_thinking {
            // THINK_START + space() + through(reasoning(until(THINK_END)), THINK_END)
            let r = chat_peg::reasoning(peg::until(THINK_END));
            let th = peg::through_s(r, THINK_END);
            let s = peg::space();
            let l = peg::literal(THINK_START);
            think_block = peg::chain([peg::ci(l), peg::ci(s), peg::ci(th)]);
        } else {
            let u = peg::until(THINK_END);
            let th = peg::through_s(u, THINK_END);
            let l = peg::literal(THINK_START);
            think_block = peg::seq2(l, th);
        }
        // a turn without reasoning starts with a bare </mm:think>
        reasoning = peg::optional(peg::choice([think_block, peg::literal(THINK_END)]));
    }
    var root = -1;
    if rf {
        let l2 = peg::literal("```");
        let s2 = peg::space();
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let s1 = peg::space();
        let l1 = peg::literal("```json");
        let response_format = peg::rule("response-format", peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(c), peg::ci(s2), peg::ci(l2)]), false);
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(response_format), peg::ci(end)]);
    } else if !tools || g.tool_choice == chat_render::ToolChoice.None {
        let c = chat_peg::content(peg::rest());
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(c), peg::ci(end)]);
    } else {
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            let root_node = chat_peg::params_schema(func);
            var invoke_body = peg::eps();
            if json_schema::node_kind(root_node) == json_schema::Kind.Object {
                mm_names.clear();
                mm_build.clear();
                invoke_body = mm3_members_of(root_node, mm_text(str("tool-", i, "-arg")));
            }
            // tool(tool_open(NS<invoke name=" + tool_name(name) + ">) + space() + body + space() + tool_close(INVOKE_END))
            let tc = chat_peg::tool_close(peg::literal(INVOKE_END));
            let s2 = peg::space();
            let s1 = peg::space();
            let l2 = peg::literal("\">");
            let tn = chat_peg::tool_name(peg::literal(name));
            let l1 = peg::literal(str(MM3_NS, "<invoke name=\""));
            let open = chat_peg::tool_open(peg::chain([peg::ci(l1), peg::ci(tn), peg::ci(l2)]));
            let fp = chat_peg::tool(peg::chain([peg::ci(open), peg::ci(s1), peg::ci(invoke_body), peg::ci(s2), peg::ci(tc)]));
            let r = peg::rule(str("tool-", i), fp, false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        let require_tools = g.tool_choice == chat_render::ToolChoice.Required;
        var tool_calls = peg::eps();
        if g.parallel_tool_calls {
            let l2 = peg::literal(FC_END);
            let s2 = peg::space();
            let s3 = peg::space();
            let z = peg::zero_or_more(peg::seq2(s3, tool_choice));
            let s1 = peg::space();
            let l1 = peg::literal(FC_START);
            tool_calls = peg::trigger_rule("tool-call", peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(tool_choice), peg::ci(z), peg::ci(s2), peg::ci(l2)]));
        } else {
            let l2 = peg::literal(FC_END);
            let s2 = peg::space();
            let s1 = peg::space();
            let l1 = peg::literal(FC_START);
            tool_calls = peg::trigger_rule("tool-call", peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(tool_choice), peg::ci(s2), peg::ci(l2)]));
        }
        if !require_tools { tool_calls = peg::optional(tool_calls); }
        let before = chat_peg::content(peg::until(FC_START));
        root = peg::chain([peg::ci(generation_prompt), peg::ci(reasoning), peg::ci(before), peg::ci(tool_calls), peg::ci(end)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!(rf || (tools && g.tool_choice == chat_render::ToolChoice.Required)));
        chat_render::add_trigger(chat_render::Trigger.Word, FC_START);
    }
}

// the mapper (common_chat_peg_minimax_m3_mapper)

var mm_stack: i64[>..<] = [];

recursive fn mm3_collect(n: i64, tag: const u8[:]) {
    for k in node_kids(n) {
        let c = peg::node_child(n, k);
        if peg::node_tag(c) == tag { mm_stack.push(c); } else { mm3_collect(c, tag); }
    }
}

fn mm3_value_node(n: i64) -> i64 {
    for k in node_kids(n) {
        let c = peg::node_child(n, k);
        let tg = peg::node_tag(c);
        if tg == chat_peg::TOOL_ARG_VALUE || tg == chat_peg::TOOL_ARG_STRING_VALUE || tg == TOOL_ARG_OBJECT || tg == TOOL_ARG_ARRAY { return c; }
    }
    return -1;
}

recursive fn mm3_value_to_json(out: u8[>..]&, id: i64, closed: bool) {
    if id < 0 { return; }
    let tg = peg::node_tag(id);
    if tg == TOOL_ARG_OBJECT { mm3_container_to_json(out, id, true, closed); return; }
    if tg == TOOL_ARG_ARRAY { mm3_container_to_json(out, id, false, closed); return; }
    if tg == chat_peg::TOOL_ARG_STRING_VALUE {
        out.push('"');
        var sanitized: u8[>..] = [];
        peg::sanitized_text(id, sanitized);
        chat_peg::escape_inner(out, sanitized);
        if closed { out.push('"'); }
        return;
    }
    // numbers and booleans as the template wrote them
    out.append(peg::node_text(id));
}

recursive fn mm3_member_to_json(out: u8[>..]&, n: i64) {
    let name_id = peg::find_by_tag(n, chat_peg::TOOL_ARG_NAME, 3);
    if name_id < 0 { return; }
    json_schema::json_string(out, peg::node_text(name_id));
    out.push(':');
    mm3_value_to_json(out, mm3_value_node(n), !node_partial(n));
}

recursive fn mm3_container_to_json(out: u8[>..]&, n: i64, is_object: bool, closed: bool) {
    let tag = if is_object { chat_peg::TOOL_ARG } else { TOOL_ARG_ITEM };
    let at0 = mm_stack.len;
    mm3_collect(n, tag);
    let count = mm_stack.len - at0;
    out.push(if is_object { '{' } else { '[' });
    var add_comma = false;
    for k in count {
        let entry = mm_stack[at0 + k];
        // an entry that writes nothing is left out
        let mark = out.len;
        if add_comma { out.push(','); }
        let m2 = out.len;
        if is_object { mm3_member_to_json(out, entry); } else { mm3_value_to_json(out, mm3_value_node(entry), !node_partial(entry)); }
        if out.len == m2 { out.resize(mark); } else { add_comma = true; }
    }
    mm_stack.resize(at0);
    if closed { out.push(if is_object { '}' } else { ']' }); }
}

recursive fn mm3_visit(n: i64) {
    let tg = peg::node_tag(n);
    if tg == chat_peg::REASONING { peg::sanitized_text(n, chat_peg::reasoning_text); return; }
    if tg == chat_peg::CONTENT { peg::sanitized_text(n, chat_peg::content_text); return; }
    if tg == chat_peg::TOOL {
        let name_id = peg::find_by_tag(n, chat_peg::TOOL_NAME, 3);
        if name_id >= 0 {
            var args: u8[>..] = [];
            mm3_container_to_json(args, n, true, !node_partial(n));
            let nm = chat_peg::keep(peg::node_text(name_id));
            let a = chat_peg::keep(args);
            chat_peg::calls.push(chat_peg::Call { name: nm, arguments: a, id: chat_peg::S { .. } });
        }
        return;
    }
    for k in node_kids(n) { mm3_visit(peg::node_child(n, k)); }
}

fn map_minimax_m3() {
    chat_peg::mapper_reset();
    mm_stack.clear();
    for n in peg::result_nodes { mm3_visit(n); }
}

// Muse Glimmer (muse-glimmer.cpp): every message starts with its recipient
// header, so the grammar is not lazy, and the special tokens are matched as
// tokens.
fn init_muse_glimmer(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    // the generation prompt is just the assistant's start: the model writes its recipient
    gp.clear();
    gp.append("<|start|>assistant");
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    for tk in ["<|start|>", "<|message|>", "<|eom|>", "<atem:function_calls>", "<atem:invoke", "<atem:parameter",
               "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>"] { preserve(tk); }
    chat_render::add_delim(chat_render::Role.Assistant, "<|start|>assistant");
    chat_render::add_delim(chat_render::Role.User, "<|start|>user");
    chat_render::add_delim(chat_render::Role.System, "<|start|>system");
    chat_render::add_delim(chat_render::Role.Tool, "<|start|>tool");
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<|start|>assistant to=self<|message|>");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content {
            gp.append("<|eom|><|start|>assistant to=user<|message|>");
            gp.append(g.continue_content);
        }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    peg::begin();
    peg::use_tokens = peg::n_tokens() > 0;     // build_chat_peg_parser(inputs.specials, ...)
    let start_token = peg::token("<|start|>");
    let message = peg::token("<|message|>");
    let eom = peg::token("<|eom|>");
    let start = peg::rule("start", peg::seq2(start_token, peg::literal("assistant")), false);
    var root = -1;
    if !extract && !include {
        root = peg::seq2(start, chat_peg::content(peg::rest()));
    } else {
        {
            let body = if extract { chat_peg::reasoning(peg::until_p(eom)) } else { chat_peg::content(peg::until_p(eom)) };
            let l = peg::literal(" to=self");
            peg::rule("analysis", peg::chain([peg::ci(l), peg::ci(message), peg::ci(body), peg::ci(eom)]), false);
        }
        let analysis = peg::ref("analysis");
        let recipient = peg::optional(peg::literal(" to=user"));
        let fc = chat_peg::content(peg::until_p(eom));
        let final_msg = peg::rule("final", peg::chain([peg::ci(recipient), peg::ci(message), peg::ci(fc)]), false);
        if rf {
            let j = peg::json();
            let node = json_schema::build_document(schema_v);
            let response_json = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
            let l2 = peg::literal("```");
            let s2 = peg::space();
            let s1 = peg::space();
            let l1 = peg::literal("```json");
            let fenced = peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(response_json), peg::ci(s2), peg::ci(l2)]);
            let ch = peg::choice2(fenced, response_json);
            let response_format = peg::rule("response-format", peg::chain([peg::ci(recipient), peg::ci(message), peg::ci(ch)]), false);
            let z = peg::zero_or_more(peg::seq2(start, analysis));
            root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(response_format)]);
        } else if tools && g.tool_choice != chat_render::ToolChoice.None {
            let cl0 = chat_peg::tool_arg_close(peg::literal("</atem:parameter>"));
            let sv0 = chat_peg::tool_arg_string_value(peg::until("</atem:parameter>"));
            let string_value = peg::through(sv0, cl0);
            var tool_choice = peg::choice([]);
            for i in json_schema::json_len(tools_v) {
                let func = function_of(i);
                guard func >= 0 else { continue; }
                let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
                var arg_rules: i64[>..] = [];
                let root_node = chat_peg::params_schema(func);
                for k in json_schema::prop_count(root_node) {
                    let pname = str(json_schema::prop_name(root_node, k));
                    let pnode = json_schema::prop_node(root_node, k);
                    var value_parser = peg::eps();
                    if json_schema::may_be_string(pnode) {
                        value_parser = string_value;
                    } else {
                        let cl = chat_peg::tool_arg_close(peg::literal("</atem:parameter>"));
                        let j = peg::json();
                        let jv = chat_peg::tool_arg_json_value(peg::schema(j, str("tool-", i, "-arg-", k, "-schema"), pnode, false));
                        value_parser = peg::seq2(jv, cl);
                    }
                    let l2 = peg::literal("\">");
                    let tan = chat_peg::tool_arg_name(peg::literal(pname));
                    let l1 = peg::literal("<atem:parameter name=\"");
                    let open = chat_peg::tool_arg_open(peg::chain([peg::ci(l1), peg::ci(tan), peg::ci(l2)]));
                    arg_rules.push(chat_peg::tool_arg(peg::seq2(open, value_parser)));
                }
                var args = peg::eps();
                if arg_rules.len > 0 {
                    let s = peg::space();
                    args = peg::zero_or_more(peg::seq2(peg::choice(arg_rules), s));
                }
                // tool_open(start_token + "assistant to=" + tool_name(name) + message)
                let tn = chat_peg::tool_name(peg::literal(name));
                let la = peg::literal("assistant to=");
                let open = chat_peg::tool_open(peg::chain([peg::ci(start_token), peg::ci(la), peg::ci(tn), peg::ci(message)]));
                // "<atem:function_calls>" + space() + "<atem:invoke name=\"NAME\">" + space() << tool_args(args) << tool_close(...)
                let b4 = peg::space();
                let b3 = peg::literal(str("<atem:invoke name=\"", name, "\">"));
                let b2 = peg::space();
                let b1 = peg::literal("<atem:function_calls>");
                let head = peg::chain([peg::ci(b1), peg::ci(b2), peg::ci(b3), peg::ci(b4)]);
                let x = peg::spaced(head, chat_peg::tool_args(args));
                let c3 = peg::literal("</atem:function_calls>");
                let c2 = peg::space();
                let c1 = peg::literal("</atem:invoke>");
                let tc = chat_peg::tool_close(peg::chain([peg::ci(c1), peg::ci(c2), peg::ci(c3)]));
                let body = peg::rule(str("tool-", i), peg::spaced(x, tc), false);
                tool_choice = peg::choice2(tool_choice, peg::seq2(open, body));
            }
            let more = if g.parallel_tool_calls { peg::zero_or_more(peg::seq2(eom, tool_choice)) } else { peg::eps() };
            let tool_calls = peg::rule("tool-calls", peg::seq2(tool_choice, more), false);
            if g.tool_choice == chat_render::ToolChoice.Required {
                let z = peg::zero_or_more(peg::seq2(start, analysis));
                root = peg::seq2(z, tool_calls);
            } else {
                let trailing = peg::optional(peg::seq2(eom, tool_calls));
                let ch = peg::choice2(tool_calls, peg::chain([peg::ci(start), peg::ci(final_msg), peg::ci(trailing)]));
                let z = peg::zero_or_more(peg::seq2(start, analysis));
                root = peg::seq2(z, ch);
            }
        } else {
            let z = peg::zero_or_more(peg::seq2(start, analysis));
            root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(final_msg)]);
        }
    }
    chat_render::parser = peg::build(root);
    if include {
        // every message starts with its recipient: the grammar is not lazy, and allows only self, user or a tool
        build_grammar(false);
    }
}

//
// Muse Spark (muse-spark.cpp): each assistant message
// "<|start|>assistant to=<recipient><|message|>...", ended by <|eom|> (more
// follow) or <|eot|>, and commentary asides
//

fn init_muse_spark(t: chat_render::Template, g: chat_render::Gen) {
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    // the generation prompt is just the assistant's start: the model writes its recipient
    gp.clear();
    gp.append("<|start|>assistant");
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    for tk in ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<atem:function_calls>", "<atem:invoke", "<atem:parameter",
               "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>"] { preserve(tk); }
    chat_render::add_delim(chat_render::Role.Assistant, "<|start|>assistant");
    chat_render::add_delim(chat_render::Role.User, "<|start|>user");
    chat_render::add_delim(chat_render::Role.System, "<|start|>system");
    chat_render::add_delim(chat_render::Role.Tool, "<|start|>tool");
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<|start|>assistant to=self<|message|>");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content {
            gp.append("<|eom|><|start|>assistant to=user<|message|>");
            gp.append(g.continue_content);
        }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    peg::begin();
    let start = peg::rule("start", peg::literal("<|start|>assistant"), false);
    var root = -1;
    if !extract && !include {
        root = peg::seq2(start, chat_peg::content(peg::rest()));
    } else {
        {
            let l2 = peg::literal("<|eom|>");
            let body = if extract { chat_peg::reasoning(peg::until("<|eom|>")) } else { chat_peg::content(peg::until("<|eom|>")) };
            let l1 = peg::literal(" to=self<|message|>");
            peg::rule("analysis", peg::chain([peg::ci(l1), peg::ci(body), peg::ci(l2)]), false);
        }
        let analysis = peg::ref("analysis");
        // commentary, content the user sees mid turn, ended by <|eom|>
        let l2 = peg::literal("<|eom|>");
        let pc = chat_peg::content(peg::until("<|eom|>"));
        let l1 = peg::literal(" to=commentary<|message|>");
        let preamble = peg::rule("preamble", peg::chain([peg::ci(l1), peg::ci(pc), peg::ci(l2)]), false);
        let aside = peg::rule("aside", peg::choice2(analysis, preamble), false);
        let recipient = peg::optional(peg::literal(" to=user"));
        let fc = chat_peg::content(peg::until_one_of(["<|eot|>", "<|eom|>"]));
        let fl = peg::literal("<|message|>");
        let final_msg = peg::rule("final", peg::chain([peg::ci(recipient), peg::ci(fl), peg::ci(fc)]), false);
        if rf {
            let j = peg::json();
            let node = json_schema::build_document(schema_v);
            let response_json = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
            let l2 = peg::literal("```");
            let s2 = peg::space();
            let s1 = peg::space();
            let l1 = peg::literal("```json");
            let fenced = peg::chain([peg::ci(l1), peg::ci(s1), peg::ci(response_json), peg::ci(s2), peg::ci(l2)]);
            let ch = peg::choice2(fenced, response_json);
            let lm = peg::literal("<|message|>");
            let response_format = peg::rule("response-format", peg::chain([peg::ci(recipient), peg::ci(lm), peg::ci(ch)]), false);
            let z = peg::zero_or_more(peg::seq2(start, analysis));
            root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(response_format)]);
        } else if tools && g.tool_choice != chat_render::ToolChoice.None {
            let cl0 = chat_peg::tool_arg_close(peg::literal("</atem:parameter>"));
            let sv0 = chat_peg::tool_arg_string_value(peg::until("</atem:parameter>"));
            let string_value = peg::through(sv0, cl0);
            var tool_choice = peg::choice([]);
            for i in json_schema::json_len(tools_v) {
                let func = function_of(i);
                guard func >= 0 else { continue; }
                let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
                var arg_rules: i64[>..] = [];
                let root_node = chat_peg::params_schema(func);
                for k in json_schema::prop_count(root_node) {
                    let pname = str(json_schema::prop_name(root_node, k));
                    let pnode = json_schema::prop_node(root_node, k);
                    var value_parser = peg::eps();
                    if json_schema::may_be_string(pnode) {
                        value_parser = string_value;
                    } else {
                        let cl = chat_peg::tool_arg_close(peg::literal("</atem:parameter>"));
                        let j = peg::json();
                        let jv = chat_peg::tool_arg_json_value(peg::schema(j, str("tool-", i, "-arg-", k, "-schema"), pnode, false));
                        value_parser = peg::seq2(jv, cl);
                    }
                    let l2 = peg::literal("\">");
                    let tan = chat_peg::tool_arg_name(peg::literal(pname));
                    let l1 = peg::literal("<atem:parameter name=\"");
                    let open = chat_peg::tool_arg_open(peg::chain([peg::ci(l1), peg::ci(tan), peg::ci(l2)]));
                    arg_rules.push(chat_peg::tool_arg(peg::seq2(open, value_parser)));
                }
                var args = peg::eps();
                if arg_rules.len > 0 {
                    let s = peg::space();
                    args = peg::zero_or_more(peg::seq2(peg::choice(arg_rules), s));
                }
                // tool(tool_open(" to=" + until("<|message|>") + ... + space()) << tool_args(args) << tool_close(...))
                let o8 = peg::space();
                let o7 = peg::literal("\">");
                let o6 = chat_peg::tool_name(peg::literal(name));
                let o5 = peg::literal("<atem:invoke name=\"");
                let o4 = peg::space();
                let o3 = peg::literal("<|message|><atem:function_calls>");
                let o2 = peg::until("<|message|>");
                let o1 = peg::literal(" to=");
                let open = chat_peg::tool_open(peg::chain([peg::ci(o1), peg::ci(o2), peg::ci(o3), peg::ci(o4), peg::ci(o5), peg::ci(o6), peg::ci(o7), peg::ci(o8)]));
                let ta = chat_peg::tool_args(args);
                let x = peg::spaced(open, ta);
                let c3 = peg::literal("</atem:function_calls>");
                let c2 = peg::space();
                let c1 = peg::literal("</atem:invoke>");
                let tc = chat_peg::tool_close(peg::chain([peg::ci(c1), peg::ci(c2), peg::ci(c3)]));
                let tp = chat_peg::tool(peg::spaced(x, tc));
                let r = peg::rule(str("tool-", i), tp, false);
                tool_choice = peg::choice2(tool_choice, r);
            }
            var tool_calls = -1;
            if g.parallel_tool_calls {
                let l = peg::literal("<|eom|>");
                let z = peg::zero_or_more(peg::chain([peg::ci(l), peg::ci(start), peg::ci(tool_choice)]));
                tool_calls = peg::trigger_rule("tool-call", peg::seq2(tool_choice, z));
            } else {
                tool_calls = peg::trigger_rule("tool-call", tool_choice);
            }
            if g.tool_choice == chat_render::ToolChoice.Required {
                let z = peg::zero_or_more(peg::seq2(start, aside));
                root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(tool_calls)]);
            } else {
                let l = peg::literal("<|eom|>");
                let trailing = peg::optional(peg::chain([peg::ci(l), peg::ci(start), peg::ci(tool_calls)]));
                let ch = peg::choice2(tool_calls, peg::seq2(final_msg, trailing));
                let z = peg::zero_or_more(peg::seq2(start, aside));
                root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(ch)]);
            }
        } else {
            let z = peg::zero_or_more(peg::seq2(start, aside));
            root = peg::chain([peg::ci(z), peg::ci(start), peg::ci(final_msg)]);
        }
    }
    chat_render::parser = peg::build(root);
    if include {
        build_grammar(!(rf || (tools && g.tool_choice == chat_render::ToolChoice.Required)));
        chat_render::add_trigger(chat_render::Trigger.Pattern, "<\\|start\\|>assistant( to=(?!self<\\|message\\|>)(?!commentary<\\|message\\|>)(?!user<\\|message\\|>)[^<]*?<\\|message\\|>)");
    }
}

//
// Harmony with XML tool calls (harmony-xml.cpp)
//

fn gbnf_literal(s: const u8[:]) -> u8[>..] { str(json_schema::t(json_schema::format_literal(json_schema::lit(s)))) }

fn init_harmony_xml(t: chat_render::Template, g: chat_render::Gen) {
    let PARAM_OPEN = "<rfl:parameter name=\"";
    let PARAM_CLOSE = "\n</rfl:parameter>";
    // the end of generation text must reach the parser: an XML call has no closer of its own
    var eog_list: const u8[:][>..] = [];
    for e in ["<|call|>", "<|return|>", "<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"] { eog_list.push(e); }
    var gp: u8[>..] = [];
    render(t, g, chat_render::Override { .. }, gp);
    chat_render::format = chat_render::Format.PegNative;
    chat_render::supports_thinking = true;
    chat_render::thinking_start.append("<|channel|>analysis<|message|>");
    chat_render::list_push(chat_render::thinking_ends, "<|end|>");
    for tk in ["<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>"] { preserve(tk); }
    for e in eog_list { preserve(e); }
    chat_render::add_delim(chat_render::Role.Assistant, "<|start|>assistant");
    chat_render::add_delim(chat_render::Role.User, "<|start|>user");
    chat_render::add_delim(chat_render::Role.System, "<|start|>developer");
    chat_render::add_delim(chat_render::Role.System, "<|start|>system");
    if chat_render::has_continuation(g) {
        gp.clear();
        gp.append("<|start|>assistant<|channel|>analysis<|message|>");
        gp.append(g.continue_reasoning);
        if g.continue_final_message == chat_render::Continue.Content {
            gp.append("<|end|><|start|>assistant<|channel|>final<|message|>");
            gp.append(g.continue_content);
        }
        chat_render::append_part(gp, 0);
    }
    chat_render::gen_prompt.append(gp);
    let tools = has_tools();
    let rf = schema_v >= 0 && json_schema::json_kind(schema_v) == json_schema::JsonKind.Object;
    let include = rf || (tools && g.tool_choice != chat_render::ToolChoice.None);
    let extract = g.reasoning_format != chat_render::ReasoningFormat.None;
    peg::begin();
    let start = peg::rule("start", peg::literal("<|start|>assistant"), false);
    var eog = peg::choice([]);
    for e in eog_list { eog = peg::choice2(eog, peg::literal(e)); }
    fn with_eog(first: const u8[:][:]) -> const u8[:][>..] {
        var l: const u8[:][>..] = [];
        for f in first { l.push(f); }
        for e in eog_list { l.push(e); }
        return l;
    }
    let analysis_open = peg::literal("<|channel|>analysis<|message|>");
    let analysis_body = peg::until_one_of(with_eog(["<|end|>", "<|constrain|><|start|>assistant", "<|start|>assistant"]));
    let ab = peg::literal("<|constrain|>");
    let aa = peg::literal("<|end|>");
    let analysis_close = peg::optional(peg::choice2(peg::choice2(aa, ab), eog));
    if extract {
        let r = chat_peg::reasoning(analysis_body);
        peg::rule("analysis", peg::chain([peg::ci(analysis_open), peg::ci(r), peg::ci(analysis_close)]), false);
    } else {
        let c = chat_peg::content(peg::seq2(analysis_body, analysis_close));
        let o = peg::atomic(chat_peg::content(analysis_open));
        peg::rule("analysis", peg::seq2(o, c), false);
    }
    let analysis = peg::ref("analysis");
    let fe = peg::literal("<|end|>");
    let fo = peg::optional(peg::choice2(fe, eog));
    let fc = chat_peg::content(peg::until_one_of(with_eog(["<|end|>"])));
    let fl = peg::literal("<|channel|>final<|message|>");
    let final_msg = peg::rule("final", peg::chain([peg::ci(fl), peg::ci(fc), peg::ci(fo)]), false);
    var root = -1;
    if rf {
        let constrain_type = peg::chars("[A-Za-z0-9_-]", 1, -1);
        let co = peg::optional(peg::literal("<|constrain|>"));
        let cs = peg::space();
        let constraint = peg::optional(peg::chain([peg::ci(cs), peg::ci(co), peg::ci(constrain_type)]));
        let re = peg::literal("<|end|>");
        let ro = peg::optional(peg::choice2(re, eog));
        let j = peg::json();
        let node = json_schema::build_document(schema_v);
        let c = chat_peg::content(peg::schema(j, "response-format-schema", node, false));
        let l2 = peg::literal("<|message|>");
        let l1 = peg::literal("<|channel|>final");
        let response_format = peg::rule("response-format", peg::chain([peg::ci(l1), peg::ci(constraint), peg::ci(l2), peg::ci(c), peg::ci(ro)]), false);
        let z = peg::zero_or_more(peg::seq2(analysis, start));
        root = peg::chain([peg::ci(start), peg::ci(z), peg::ci(response_format)]);
    } else if tools && g.tool_choice != chat_render::ToolChoice.None {
        // a missing closing tag is tolerated
        let ve0 = [PARAM_OPEN, "<|end|>"];
        let value_ends = with_eog(ve0);
        var string_ends: const u8[:][>..] = [];
        string_ends.push(PARAM_CLOSE);
        var ends_text: u8[>..] = [];
        for e in value_ends { chat_render::list_push(ends_text, str("\n", e)); }
        var start_e = 0;
        for i in ends_text.len { if ends_text[i] == 0 { string_ends.push(ends_text[start_e..i]); start_e = i + 1; } }
        var next_open = peg::choice([]);
        for e in value_ends { next_open = peg::choice2(next_open, peg::literal(e)); }
        let gb = str(gbnf_literal("\n"), " ", gbnf_literal(PARAM_CLOSE[1..]), "?");
        // literal(PARAM_CLOSE) | (literal("\n") + peek(optional(literal("\n")) + next_open))
        let pk_o = peg::optional(peg::literal("\n"));
        let pk = peg::peek(peg::seq2(pk_o, next_open));
        let nl = peg::literal("\n");
        let b = peg::seq2(nl, pk);
        let a = peg::literal(PARAM_CLOSE);
        let arg_close = chat_peg::tool_arg_close(peg::gbnf(peg::choice2(a, b), gb));
        let string_value = chat_peg::tool_arg_string_value(peg::until_one_of(string_ends));
        let tc = chat_peg::tool_arg_close(peg::literal(PARAM_CLOSE));
        var arg_string = peg::rule("rfl-arg-string", peg::through(string_value, tc), false);
        // the parser also accepts a value with no closing tag, the grammar still requires the closing tag
        let mo = peg::optional(peg::literal("\n"));
        let mp = peg::peek(peg::seq2(mo, next_open));
        let mn = peg::literal("\n");
        let mc = chat_peg::tool_arg_close(peg::seq2(mn, mp));
        let missing_close = peg::seq2(string_value, mc);
        arg_string = peg::gbnf(peg::choice2(arg_string, missing_close), "rfl-arg-string");
        let arg_sep = peg::optional(peg::literal("\n"));
        var call_close_gbnf = gbnf_literal("<|end|>");
        for e in eog_list { call_close_gbnf.append(" | "); call_close_gbnf.append(gbnf_literal(e)); }
        let cp = peg::peek(peg::literal("<|start|>assistant"));
        let ce = peg::literal("<|end|>");
        let call_close = peg::gbnf(peg::choice2(peg::choice2(ce, eog), cp), str("(", call_close_gbnf, ")?"));
        var tool_choice = peg::choice([]);
        for i in json_schema::json_len(tools_v) {
            let func = function_of(i);
            guard func >= 0 else { continue; }
            let name = str(chat_peg::jstr(chat_peg::jget(func, "name")));
            var arg_rules: i64[>..] = [];
            let root_node = chat_peg::params_schema(func);
            for k in json_schema::prop_count(root_node) {
                let rule_name = str("tool-", i, "-arg-", k);
                let pname = str(json_schema::prop_name(root_node, k));
                let pnode = json_schema::prop_node(root_node, k);
                let l2 = peg::literal("\">\n");
                let tan = chat_peg::tool_arg_name(peg::literal(pname));
                let l1 = peg::literal(PARAM_OPEN);
                let arg_open = chat_peg::tool_arg_open(peg::chain([peg::ci(l1), peg::ci(tan), peg::ci(l2)]));
                let types = json_schema::value_types(pnode);
                let string_bit = 1 << json_schema::TYPE_STRING;
                let container_bits = (1 << json_schema::TYPE_OBJECT) | (1 << json_schema::TYPE_ARRAY);
                var arg_value = peg::eps();
                if (types & string_bit) == 0 && (types & container_bits) != 0 {
                    // the schema's grammar fixes the key order, the model keeps its own
                    arg_value = peg::seq2(chat_peg::tool_arg_json_value(peg::json()), arg_close);
                } else if (types & string_bit) == 0 {
                    let j = peg::json();
                    let jv = chat_peg::tool_arg_json_value(peg::schema(j, str(rule_name, "-schema"), pnode, false));
                    arg_value = peg::seq2(jv, arg_close);
                } else if types == string_bit {
                    arg_value = arg_string;
                } else {
                    var json_value = peg::choice([]);
                    if (types & (1 << json_schema::TYPE_OBJECT)) != 0 { json_value = peg::choice2(json_value, peg::json_object()); }
                    if (types & (1 << json_schema::TYPE_ARRAY)) != 0 { json_value = peg::choice2(json_value, peg::json_array()); }
                    if (types & ((1 << json_schema::TYPE_NUMBER) | (1 << json_schema::TYPE_INTEGER))) != 0 { json_value = peg::choice2(json_value, peg::json_number()); }
                    if (types & (1 << json_schema::TYPE_BOOLEAN)) != 0 { json_value = peg::choice2(json_value, peg::json_bool()); }
                    if (types & (1 << json_schema::TYPE_NULL)) != 0 { json_value = peg::choice2(json_value, peg::json_null()); }
                    let at = peg::atomic(peg::seq2(chat_peg::tool_arg_json_value(json_value), arg_close));
                    arg_value = peg::gbnf(peg::choice2(at, arg_string), "rfl-arg-string");
                }
                arg_rules.push(peg::rule(rule_name, chat_peg::tool_arg(peg::seq2(arg_open, arg_value)), false));
            }
            if arg_rules.len == 0 {
                let any_name = peg::chars("[^\"\\n<]", 1, -1);
                let l2 = peg::literal("\">\n");
                let tan = chat_peg::tool_arg_name(any_name);
                let l1 = peg::literal(PARAM_OPEN);
                let open = chat_peg::tool_arg_open(peg::chain([peg::ci(l1), peg::ci(tan), peg::ci(l2)]));
                arg_rules.push(peg::rule(str("tool-", i, "-arg-any"), chat_peg::tool_arg(peg::seq2(open, arg_string)), false));
            }
            let args = peg::zero_or_more(peg::seq2(peg::choice(arg_rules), arg_sep));
            // tool(tool_open(" to=" + tool_name(name) + "<|channel|>analysis <|constrain|>xml<|message|>") + tool_args(args) + tool_close(call_close))
            let tc = chat_peg::tool_close(call_close);
            let ta = chat_peg::tool_args(args);
            let l2 = peg::literal("<|channel|>analysis <|constrain|>xml<|message|>");
            let tn = chat_peg::tool_name(peg::literal(name));
            let l1 = peg::literal(" to=");
            let open = chat_peg::tool_open(peg::chain([peg::ci(l1), peg::ci(tn), peg::ci(l2)]));
            let call = chat_peg::tool(peg::chain([peg::ci(open), peg::ci(ta), peg::ci(tc)]));
            let r = peg::rule(str("tool-", i), call, false);
            tool_choice = peg::choice2(tool_choice, r);
        }
        var calls = tool_choice;
        if g.parallel_tool_calls {
            let z = peg::zero_or_more(peg::seq2(start, tool_choice));
            calls = peg::seq2(tool_choice, z);
        }
        let tool_call = peg::trigger_rule("tool-call", calls);
        if g.tool_choice == chat_render::ToolChoice.Required {
            let z = peg::zero_or_more(peg::seq2(analysis, start));
            root = peg::chain([peg::ci(start), peg::ci(z), peg::ci(tool_call)]);
        } else {
            let c = chat_peg::content(peg::rest());
            let ch = peg::choice2(peg::choice2(tool_call, final_msg), c);
            let z = peg::zero_or_more(peg::seq2(analysis, start));
            root = peg::chain([peg::ci(start), peg::ci(z), peg::ci(ch)]);
        }
    } else {
        let rest = peg::rest();
        let unsolicited = peg::rule("unsolicited", peg::atomic(peg::seq2(peg::literal(" to="), rest)), false);
        // output without a channel header is content, not a failed request
        let c = chat_peg::content(peg::rest());
        let ch = peg::choice2(peg::choice2(final_msg, unsolicited), c);
        let z = peg::zero_or_more(peg::seq2(analysis, start));
        root = peg::chain([peg::ci(start), peg::ci(z), peg::ci(ch)]);
    }
    chat_render::parser = peg::build(root);
    if include {
        let lazy = !(rf || (tools && g.tool_choice == chat_render::ToolChoice.Required));
        build_grammar(lazy);
        if lazy {
            chat_render::add_trigger(chat_render::Trigger.Pattern, "^\\s+to$");
            chat_render::add_trigger(chat_render::Trigger.Pattern, "<\\|start\\|>assistant(\\s+to)");
        }
    }
}
