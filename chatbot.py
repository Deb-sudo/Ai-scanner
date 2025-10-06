from transformers import pipeline, set_seed
import sys

# --- Configuration ---
MODEL_NAME = "distilgpt2"   # smaller than gpt2; change to "gpt2" or other local model if you want
SEED = 42
MAX_NEW_TOKENS = 100
TEMPERATURE = 0.7
TOP_P = 0.9
HISTORY_TURNS = 6          # keep last N turns in the prompt context

# --- Initialize generator ---
set_seed(SEED)
generator = pipeline("text-generation", model=MODEL_NAME, device=-1)  # device=-1 => CPU; set device=0 for GPU

def build_prompt(history, user_input):
    """
    Build a prompt from conversation history and the new user input.
    Keep it simple: "User: ...\nAssistant: ..." turns.
    """
    turns = history[-HISTORY_TURNS:]
    prompt = ""
    for h in turns:
        # expect each history entry like ("user", "text") or ("assistant", "text")
        role, text = h
        if role == "user":
            prompt += f"User: {text}\n"
        else:
            prompt += f"Assistant: {text}\n"
    prompt += f"User: {user_input}\nAssistant:"
    return prompt

def generate_response(prompt):
    """
    Generate a single reply from the model using generation parameters.
    """
    outputs = generator(
        prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        num_return_sequences=1,
    )
    # outputs is a list of dicts with 'generated_text'
    text = outputs[0]["generated_text"]
    # generated_text contains the full prompt + continuation, so strip prompt prefix
    return text[len(prompt):].strip()

def main():
    print("Local AI Chatbot (type 'exit' or Ctrl+C to quit)\n")
    history = []
    try:
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("Goodbye!")
                break

            prompt = build_prompt(history, user_input)
            response = generate_response(prompt)

            # Minimal post-processing: stop at newline for brevity if model continues long
            # and strip trailing incomplete sentences if needed.
            # You can do more complex postprocessing (stop tokens, moderation checks, etc.)
            response = response.split("\n")[0].strip()

            print("Assistant:", response)
            # Add to history
            history.append(("user", user_input))
            history.append(("assistant", response))

    except KeyboardInterrupt:
        print("\nExiting. Bye!")
        sys.exit(0)

if __name__ == "__main__":
    main()
