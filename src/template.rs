//! Chat templates, applied by the harness so every runtime is fed identical bytes (`--raw`).

/// Qwen3's ChatML. With `thinking` off the assistant turn opens with an empty think block —
/// byte-identical to lemur's `chat_prompt`; with it on the model opens its own `<think>`.
/// `prefill` is text the assistant turn starts with (RULER's answer prefix).
pub fn qwen3(user: &str, thinking: bool, prefill: &str) -> String {
    let think = if thinking { "" } else { "<think>\n\n</think>\n\n" };
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{think}{prefill}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_off_matches_lemur_chat_prompt() {
        // lemur crates/lemur/src/lib.rs chat_prompt, copied verbatim.
        let lemur = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(qwen3("hi", false, ""), lemur);
    }

    #[test]
    fn thinking_on_leaves_the_think_block_to_the_model() {
        assert_eq!(qwen3("hi", true, ""), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn prefill_follows_the_opened_turn() {
        assert!(qwen3("q", false, " The answer is").ends_with("</think>\n\n The answer is"));
    }
}
