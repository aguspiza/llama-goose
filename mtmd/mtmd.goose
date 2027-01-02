// Multimodal input, as llama.cpp's tools/mtmd: a prompt whose media markers
// become images and audio, each encoded into the embeddings the text model
// reads in place of tokens, between the tokens its model wraps them in.
// port-of: tools/mtmd/mtmd.cpp tools/mtmd/mtmd-helper.cpp
import std;
import llama from "../llama";
import llama.vocab;
import .image;
import .clip;
import .audio;
import .gen_audio;
import .helper_gen;
import .kokoro;
import .soprano;
import .qwen3tts;
import .tinyvoca;
import .chatterbox;
import .chatterbox_ref;
import .pockettts;
import .reverb;
namespace mtmd;

// mtmd_default_marker
let MARKER = "<__media__>";

enum ChunkKind { Text, Image, Audio }

// A piece of the prompt (mtmd_input_chunk): text tokens, chunk_tokens[at..at + n],
// an image's pixels, chunk_pixels[at..at + nx * ny * 3], or an audio chunk's
// log-mel spectrogram there (nx frames of ny mels, chunk_mel), which encode
// into n tokens; media: the bitmap it comes from (-1 for text), the image's
// index among the prompt's (HunyuanVL's XD-RoPE reads it).
struct Chunk { kind: ChunkKind, at: i64, n: i64, nx: i64, ny: i64, media: i64, viewsep: bool = false }   // viewsep: deepseekocr's overview

var chunks: Chunk[>..] = [];
var chunk_tokens: i32[>..] = [];
var chunk_pixels: f32[>..] = [];

// The images and audio given for a prompt (mtmd_bitmap), decoded, in the
// order of its markers: an image's nx by ny pixels from bitmap_pixels[at..],
// an audio's nx samples from bitmap_samples[at..]; each one's id, the
// SHA-256 of its file, in bitmap_ids[32 * i..].
struct Bitmap { nx: i64, ny: i64, at: i64, audio: bool = false }
var bitmaps: Bitmap[>..] = [];
var bitmap_pixels: u8[>..] = [];
var bitmap_samples: f32[>..] = [];
var bitmap_ids: u8[>..] = [];

fn clear_bitmaps() {
    bitmaps.clear();
    bitmap_pixels.clear();
    bitmap_samples.clear();
    bitmap_ids.clear();
}

// The mmproj's audio encoder (ctx_a), which load_audio_encoder loads beside
// a vision clip; none unless has_audio.
var aclip = Clip { .. };
var has_audio = false;
// LFM3-Omni wraps its audio in the image's markers; LFM3-Audio, with no
// vision encoder, puts it bare
var audio_in_image_span = false;

fn load_audio_encoder(v: Clip&) -> bool {
    if has_audio { free_clip(aclip); }
    has_audio = load_audio(aclip, v);
    audio_in_image_span = has_audio && aclip.proj == Projector.Lfm3a && v.proj != Projector.Unknown;
    return has_audio;
}

// An image or audio file's bytes decoded into the next bitmap
// (mtmd_helper_bitmap_init_from_buf); false if they are neither, or audio
// without an audio encoder.
fn add_bitmap(bytes: const u8[:]) -> bool {
    if is_audio_file(bytes) {
        if !has_audio {
            write_stderr("This model does not support audio input\n");
            return false;
        }
        var pcm: f32[>..] = [];
        if !decode_audio(bytes, aclip.audio_sample_rate, pcm) {
            write_stderr("Unable to read WAV audio file from buffer\n");
            return false;
        }
        bitmaps.push(Bitmap { nx: pcm.len, ny: 1, at: bitmap_samples.len, audio: true });
        bitmap_samples.append(pcm);
        let at = bitmap_ids.len;
        bitmap_ids.resize(at + 32, 0);
        c_sha256(bytes, bitmap_ids[at..at + 32]);
        return true;
    }
    var img = ImageU8 { nx: 0, ny: 0, buf: [] };
    guard decode_image(bytes, img) else { return false; }
    bitmaps.push(Bitmap { nx: img.nx, ny: img.ny, at: bitmap_pixels.len });
    bitmap_pixels.append(img.buf);
    let at = bitmap_ids.len;
    bitmap_ids.resize(at + 32, 0);
    c_sha256(bytes, bitmap_ids[at..at + 32]);
    return true;
}

fn bitmap_id(i: i64) -> const u8[:] { bitmap_ids[32 * i..32 * i + 32] }

// The bitmap whose chunks add_media is adding.
var cur_media = -1;

fn chunk_text(k: Chunk) -> const i32[:] { chunk_tokens[k.at..k.at + k.n] }
fn chunk_image(k: Chunk) -> const f32[:] { chunk_pixels[k.at..k.at + k.nx * k.ny * 3] }

// The token whose piece is text (lookup_token).
fn lookup_token(text: const u8[:]) -> i32 {
    var p: u8[>..] = [];
    for id in vocab::n_tokens() {
        p.clear();
        vocab::token_to_piece(id as i32, p, 0, true);
        if p == text { return id as i32; }
    }
    return vocab::TOKEN_NULL;
}

// Tokens appended to the last chunk if it is text, else in a new one (add_text).
fn add_tokens(toks: const i32[:]) {
    guard toks.len > 0 else { return; }
    if chunks.len == 0 || chunks[chunks.len - 1].kind != ChunkKind.Text || chunks[chunks.len - 1].at + chunks[chunks.len - 1].n != chunk_tokens.len {
        chunks.push(Chunk { kind: ChunkKind.Text, at: chunk_tokens.len, n: 0, nx: 0, ny: 0, media: -1 });
    }
    chunk_tokens.append(toks);
    chunks[chunks.len - 1].n += toks.len;
}

fn add_text(text: const u8[:], parse_special: bool) {
    var toks: i32[>..] = [];
    vocab::tokenize(text, false, parse_special, toks);
    add_tokens(toks);
}

fn add_token(t: i32) { add_tokens([t]); }

// An audio's chunks: its begin marker, a chunk for each 30 s of its log-mel
// spectrogram (Qwen3-ASR's, each 8 s), its end marker (add_media's audio;
// Qwen2.5-Omni's <|audio_bos|> and <|audio_eos|>, Gemma 4's <|audio> and
// <audio|>, Qwen3-ASR's <|audio_start|> and <|audio_end|>, Voxtral's
// [BEGIN_AUDIO] alone, none for Ultravox, GLM-ASR, LFM2-Audio and
// LFM3-Audio, LFM3-Omni's the image's); false if it cannot be preprocessed.
fn add_audio(samples: const f32[:]) -> bool {
    var mels: f32[>..] = [];
    var lens: i64[>..] = [];
    let ok = match aclip.proj {
        Gemma4a => gemma4a_mels(aclip, samples, mels, lens),
        Qwen3a => qwen3a_mels(aclip, samples, mels, lens),
        Lfm2a => lfm2a_mels(aclip, samples, mels, lens),
        Lfm3a => lfm3a_mels(aclip, samples, mels, lens),
        Qwen3ttsSpkenc => qwen3tts_spk_mels(aclip, samples, mels, lens),
        CohereAsrV2 => cohere_mels(aclip, samples, mels, lens),
        HiggsAudio => higgs_audio_mels(aclip, samples, mels, lens),
        _ => whisper_mels(aclip, samples, mels, lens),
    };
    if !ok {
        write_stderr("Unable to preprocess audio\n");
        return false;
    }
    let beg = match aclip.proj { Gemma4a => "<|audio>", Qwen3a => "<|audio_start|>", Voxtral => "[BEGIN_AUDIO]", Ultravox, Glma, Lfm2a, CohereAsrV2, Qwen3ttsSpkenc => "",
                                 Lfm3a => if audio_in_image_span { "<|vision_start|>" } else { "" }, _ => "<|audio_bos|>" };
    let end = match aclip.proj { Gemma4a => "<audio|>", Qwen3a => "<|audio_end|>", Voxtral, Ultravox, Glma, Lfm2a, CohereAsrV2, Qwen3ttsSpkenc => "",
                                 Lfm3a => if audio_in_image_span { "<|vision_end|>" } else { "" }, _ => "<|audio_eos|>" };
    if beg.len > 0 { add_text(beg, true); }
    var at = 0;
    for nx in lens {
        let n = aclip.n_mel_bins * nx;
        chunks.push(Chunk { kind: ChunkKind.Audio, at: chunk_pixels.len, n: n_audio_tokens(aclip, nx),
                            nx: nx, ny: aclip.n_mel_bins, media: cur_media });
        chunk_pixels.append(mels[at..at + n]);
        at += n;
    }
    if end.len > 0 { add_text(end, true); }
    return true;
}

fn chunk_mel(k: Chunk) -> const f32[:] { chunk_pixels[k.at..k.at + k.nx * k.ny] }

fn add_image(c: Clip&, img: ImageF32&) {
    chunks.push(Chunk { kind: ChunkKind.Image, at: chunk_pixels.len, n: n_output_tokens(c, img.nx, img.ny, img.viewsep), nx: img.nx, ny: img.ny,
                        media: cur_media, viewsep: img.viewsep });
    chunk_pixels.append(img.buf);
}

// The images added so far in this tokenize (mtmd_tokenizer's n_images_added).
var n_images_added = 0;

// An image's chunks, and the tokens around them (add_media).
fn add_media(c: Clip&, img: ImageU8&) {
    var pp = Preproc { .. };
    preprocess(c, img, pp);
    let n = pp.slice_nx * pp.slice_ny * 3;
    if c.proj == Projector.Gemma3 || is_qwen_vl(c) || c.proj == Projector.Lfm3vl || c.proj == Projector.Magevl || c.proj == Projector.Youtuvl {
        // <start_of_image> ... <end_of_image>, <|vision_start|> ... <|vision_end|> (Qwen-VL, LFM3-VL, Mage-VL, Youtu-VL)
        let qwen = c.proj != Projector.Gemma3;
        add_text(if qwen { "<|vision_start|>" } else { "<start_of_image>" }, true);
        var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
        f.buf.append(pp.slices[..n]);
        add_image(c, f);
        add_text(if qwen { "<|vision_end|>" } else { "<end_of_image>" }, true);
        return;
    }
    if c.proj == Projector.DeepseekOcr {
        // the rows of tiles, the overview last (ov_img_first false), "\n" after (img_end)
        for i in pp.n_slices {
            var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
            f.buf.append(pp.slices[i * n..(i + 1) * n]);
            add_image(c, f);
        }
        add_image(c, pp.overview);
        add_text("\n", true);
        return;
    }
    if c.proj == Projector.Gemma4v {
        // <|image> the image <image|>
        add_text("<|image>", true);
        var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
        f.buf.append(pp.slices[..n]);
        add_image(c, f);
        add_text("<image|>", true);
        return;
    }
    if c.proj == Projector.HunyuanVl {
        // its placeholders 100 and 101 around the image (fullwidth bars, U+2581)
        add_text("<｜hy_place▁holder▁no▁100｜>", true);
        var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
        f.buf.append(pp.slices[..n]);
        add_image(c, f);
        add_text("<｜hy_place▁holder▁no▁101｜>", true);
        return;
    }
    if c.proj == Projector.Lightonocr || c.proj == Projector.DotsOcr {
        // <|im_start|> the image <|im_end|>, <|img|> the image <|endofimg|>
        let dots = c.proj == Projector.DotsOcr;
        add_text(if dots { "<|img|>" } else { "<|im_start|>" }, true);
        var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
        f.buf.append(pp.slices[..n]);
        add_image(c, f);
        add_text(if dots { "<|endofimg|>" } else { "<|im_end|>" }, true);
        return;
    }
    if c.proj == Projector.Paddleocr {
        // <|IMAGE_START|> the image <|IMAGE_END|>
        add_text("<|IMAGE_START|>", true);
        var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
        f.buf.append(pp.slices[..n]);
        add_image(c, f);
        add_text("<|IMAGE_END|>", true);
        return;
    }
    if c.proj == Projector.Glm4v {
        // <|begin_of_image|> the image <|end_of_image|>
        add_text("<|begin_of_image|>", true);
        var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
        f.buf.append(pp.slices[..n]);
        add_image(c, f);
        add_text("<|end_of_image|>", true);
        return;
    }
    if c.proj == Projector.Lfm2 {
        // <|image_start|> the image <|image_end|>, or each tile after its
        // row and column, then <|img_thumbnail|> and the thumbnail
        add_text("<|image_start|>", true);
        if pp.has_overview {
            for y in pp.grid_y {
                for x in pp.grid_x {
                    add_text(str("<|img_row_", y + 1, "_col_", x + 1, "|>"), true);
                    let i = y * pp.grid_x + x;
                    var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
                    f.buf.append(pp.slices[i * n..(i + 1) * n]);
                    add_image(c, f);
                }
            }
            add_token(lookup_token("<|img_thumbnail|>"));
            add_image(c, pp.overview);
        } else {
            var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
            f.buf.append(pp.slices[..n]);
            add_image(c, f);
        }
        add_text("<|image_end|>", true);
        return;
    }
    if c.proj == Projector.Minicpmv || c.proj == Projector.Minicpmv46 {
        // <image> the overview </image>; then 2.6's <slice> each slice </slice>, or
        // 2.5's <slice> <image> each slice </image> ... </slice>; "\n" between rows;
        // 4.6's <image_id>N</image_id> first (has_prompt_img_id), N the image's index
        if c.proj == Projector.Minicpmv46 { add_text(str("<image_id>", n_images_added, "</image_id>"), true); }
        add_token(lookup_token("<image>"));
        add_image(c, pp.overview);
        add_token(lookup_token("</image>"));
        guard pp.n_slices > 0 else { return; }
        let v25 = c.proj == Projector.Minicpmv && c.minicpmv_version == 2;
        if v25 { add_token(lookup_token("<slice>")); }
        for y in pp.grid_y {
            for x in pp.grid_x {
                add_token(lookup_token(if v25 { "<image>" } else { "<slice>" }));
                let i = y * pp.grid_x + x;
                var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
                f.buf.append(pp.slices[i * n..(i + 1) * n]);
                add_image(c, f);
                add_token(lookup_token(if v25 { "</image>" } else { "</slice>" }));
            }
            if y != pp.grid_y - 1 { add_token(lookup_token("\n")); }
        }
        if v25 { add_token(lookup_token("</slice>")); }
        return;
    }
    if c.proj == Projector.Ldp || c.proj == Projector.Ldpv2 || c.proj == Projector.GlmEdge || c.proj == Projector.JanusPro {
        // MobileVLM and V2, glm-edge-v, Janus-Pro: the one image, no tokens around (glm-edge's begin and end are embeddings)
        var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
        f.buf.append(pp.slices[..n]);
        add_image(c, f);
        return;
    }
    if c.proj == Projector.Mlp {
        // llava-uhd: the slices, row after row, then the overview, no tokens around
        for i in pp.n_slices {
            var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
            f.buf.append(pp.slices[i * n..(i + 1) * n]);
            add_image(c, f);
        }
        add_image(c, pp.overview);
        return;
    }
    if c.proj == Projector.Internvl {
        // <img> the slices, row after row, then the overview </img>
        add_text("<img>", true);
        for i in pp.n_slices {
            var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
            f.buf.append(pp.slices[i * n..(i + 1) * n]);
            add_image(c, f);
        }
        add_image(c, pp.overview);
        add_text("</img>", true);
        return;
    }
    // idefics3: the slices first, row after row, each after its row and
    // column, a new line between rows; then the overview
    for y in pp.grid_y {
        for x in pp.grid_x {
            add_text(str("<fake_token_around_image><row_", y + 1, "_col_", x + 1, ">"), true);
            let i = y * pp.grid_x + x;
            var f = ImageF32 { nx: pp.slice_nx, ny: pp.slice_ny, buf: [] };
            f.buf.append(pp.slices[i * n..(i + 1) * n]);
            add_image(c, f);
        }
        if y != pp.grid_y - 1 { add_token(lookup_token("\n")); }
    }
    add_token(lookup_token("\n\n"));
    add_token(lookup_token("<fake_token_around_image>"));
    add_token(lookup_token("<global-img>"));
    add_image(c, pp.overview);
    add_token(lookup_token("<fake_token_around_image>"));
}

// The text model's decoder start token when it is an encoder-decoder one
// (llama_model_decoder_start_token, -1 for none), set by the program.
var enc_dec = false;
var decoder_start: i32 = -1;
fn set_encoder_decoder(start: i32) {
    enc_dec = true;
    decoder_start = start;
}

// The chunks of text, whose markers stand for images, in order (mtmd_tokenize);
// add_special: the vocabulary's BOS first (and its EOS last). false when the
// markers are not as many as the images.
fn tokenize(c: Clip&, text: const u8[:], add_special: bool, marker: const u8[:] = MARKER) -> bool {
    n_images_added = 0;
    chunks.clear();
    chunk_tokens.clear();
    chunk_pixels.clear();
    var i_img = 0;
    var start = 0;
    var i = 0;
    while i <= text.len {
        let at_marker = i + marker.len <= text.len && text[i..i + marker.len] == marker;
        if at_marker || i == text.len {
            if i > start { add_text(text[start..i], true); }
            if !at_marker { break; }
            guard i_img < bitmaps.len else { return markers_mismatch(text, marker); }
            let bm = bitmaps[i_img];
            cur_media = i_img;
            if bm.audio {
                if !add_audio(bitmap_samples[bm.at..bm.at + bm.nx]) { return false; }
            } else {
                var img = ImageU8 { nx: bm.nx, ny: bm.ny, buf: [] };
                img.buf.append(bitmap_pixels[bm.at..bm.at + bm.nx * bm.ny * 3]);
                add_media(c, img);
                n_images_added++;
            }
            i_img++;
            i += marker.len;
            start = i;
            continue;
        }
        i++;
    }
    guard i_img == bitmaps.len else { return markers_mismatch(text, marker); }
    // an encoder-decoder model starts the decoder with its decoder start
    // token instead of BOS; its media go to the encoder, so the token goes to
    // the first text chunk after them
    let tok_first = if enc_dec { decoder_start } else if vocab::add_bos { vocab::special_bos_id } else { -1 };
    if add_special && tok_first >= 0 {
        var i_first = 0;
        while enc_dec && i_first < chunks.len && chunks[i_first].kind != ChunkKind.Text { i_first++; }
        if i_first < chunks.len && chunks[i_first].kind == ChunkKind.Text {
            var toks: i32[>..] = [];
            toks.push(tok_first);
            toks.append(chunk_text(chunks[i_first]));
            // the chunk's tokens rewritten with the token first, at the end of the list
            chunks[i_first].at = chunk_tokens.len;
            chunks[i_first].n = toks.len;
            chunk_tokens.append(toks);
        } else {
            let at = chunk_tokens.len;
            chunk_tokens.push(tok_first);
            chunks.push(Chunk { kind: ChunkKind.Text, at: 0, n: 0, nx: 0, ny: 0, media: -1 });
            var j = chunks.len - 1;
            while j > i_first { chunks[j] = chunks[j - 1]; j--; }
            chunks[i_first] = Chunk { kind: ChunkKind.Text, at: at, n: 1, nx: 0, ny: 0, media: -1 };
        }
    }
    if add_special && vocab::add_eos { add_token(vocab::special_eos_id); }
    return true;
}

fn markers_mismatch(text: const u8[:], marker: const u8[:]) -> bool {
    var n = 0;
    var i = find(text, marker);
    while i >= 0 {
        n++;
        let j = find(text[i + marker.len..], marker);
        i = if j < 0 { -1 } else { i + marker.len + j };
    }
    write_stderr(str("mtmd_tokenize: error: number of bitmaps (", bitmaps.len, ") does not match number of markers (", n, ")\n"));
    return false;
}

// Whether a model's image tokens see each other (mtmd_decode_use_non_causal).
fn use_non_causal(c: Clip&) -> bool { c.proj == Projector.Gemma3 }

// Whether an image's chunks keep the normal positions under M-RoPE: MiniCPM-V's
// overview and slices (split_batch_to_chunk makes them with nx the tokens, ny
// 1 and MTMD_POS_TYPE_NORMAL).
fn normal_image_pos(c: Clip&) -> bool { c.proj == Projector.Minicpmv || c.proj == Projector.Minicpmv46 }

// The positions an image chunk takes in the text model (mtmd_input_chunk_get_n_pos):
// under M-RoPE, as many as its longer side's tokens; HunyuanVL's and MiniCPM-V's, one a token.
fn chunk_n_pos(c: Clip&, k: Chunk) -> i64 {
    guard k.kind == ChunkKind.Image && use_mrope() && c.proj != Projector.HunyuanVl && !normal_image_pos(c) else { return k.n; }
    return max(n_output_tokens_x(c, k.nx), n_output_tokens_y(c, k.ny));
}

// An image chunk's positions in the text model from pos_0 on, one per token
// (planes 0, t) and, under M-RoPE, its 4 planes, section after section: t,
// the token's row, its column, 0 (mtmd_image_tokens_get_decoder_pos,
// set_position_mrope_2d).
fn chunk_positions(c: Clip&, k: Chunk, pos_0: i64, pos: i64[>..]&, planes: i64[>..]&) {
    pos.clear();
    planes.clear();
    guard use_mrope() else {
        for j in k.n { pos.push(pos_0 + j); }
        return;
    }
    if k.kind == ChunkKind.Audio || normal_image_pos(c) {
        // set_position_mrope_1d, and MTMD_POS_TYPE_NORMAL's: the same position in every plane
        for j in k.n { pos.push(pos_0 + j); }
        for _ in 4 { planes.append(pos); }
        return;
    }
    if c.proj == Projector.HunyuanVl {
        // [BOI] and [EOI] at t in every plane; the rows' tokens and newlines
        // at their column, their row and the image's index (XD-RoPE)
        let row_n = k.nx / c.patch_size / c.n_merge + 1;
        for j in k.n { pos.push(pos_0 + j); }
        planes.append(pos);
        for j in k.n { planes.push(if j == 0 || j == k.n - 1 { pos_0 + j } else { (j - 1) % row_n }); }
        for j in k.n { planes.push(if j == 0 || j == k.n - 1 { pos_0 + j } else { (j - 1) / row_n }); }
        for j in k.n { planes.push(if j == 0 || j == k.n - 1 { pos_0 + j } else { k.media }); }
        return;
    }
    let nx = n_output_tokens_x(c, k.nx);
    for j in k.n { pos.push(pos_0); }
    planes.append(pos);
    for j in k.n { planes.push(pos_0 + j / nx); }
    for j in k.n { planes.push(pos_0 + j % nx); }
    for j in k.n { planes.push(0); }
}
