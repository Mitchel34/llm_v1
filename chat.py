import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

def main():
    model_dir = "models/encyclopedia-model"
    
    print(f"Loading pipeline from {model_dir}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir)
        
        # Determine appropriate device
        device_num = -1  # Default to CPU
        if torch.backends.mps.is_available():
            device_num = "mps"
            
        generator = pipeline('text-generation', model=model, tokenizer=tokenizer, device=device_num)
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure you have run training.py successfully first.")
        return
        
    print("\n--- Encyclopedia LLM Inference ---\n")
    print("Type 'quit' or 'exit' to stop the conversation.")
    print("Enter a topic or question related to Space Exploration...")
    
    while True:
        try:
            prompt = input("\nUser: ")
            if prompt.lower() in ['quit', 'exit']:
                break
                
            print("\nGenerating...")
            # We provide the prompt and generate continuation.
            output = generator(
                prompt, 
                max_length=100, 
                num_return_sequences=1,
                pad_token_id=tokenizer.eos_token_id,
                temperature=0.7,
                do_sample=True,
                repetition_penalty=1.2
            )
            
            generated_text = output[0]['generated_text']
            
            print(f"Assistant: {generated_text}")
            
        except KeyboardInterrupt:
            break
            
    print("\nExiting chat.")

if __name__ == "__main__":
    main()
