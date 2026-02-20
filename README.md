# Encyclopedia LLM Pipeline

This project is a localized pipeline for downloading encyclopedia data (specifically Wikipedia articles) and fine-tuning a small causal language model (`distilgpt2`) to discuss the information. It is designed to be lightweight enough to run and train locally on consumer hardware like an Apple Silicon Mac.

## Features

- **Data Fetching:** Automatically accesses the Wikipedia API to retrieve articles within a specified category (e.g., Space Exploration).
- **Text Processing:** Cleans and formats the articles into a unified text dataset suitable for causal language modeling.
- **Local Fine-Tuning:** Leverages the Hugging Face `transformers` library to fine-tune `distilgpt2`, specifically optimized to utilize Metal Performance Shaders (MPS) for Apple Silicon and appropriately batched for 32GB RAM environments.
- **Interactive Inference:** Includes a terminal-based chat interface to interact with the fine-tuned model and test its knowledge retention.

## Prerequisites

- Python 3.8+
- [PyTorch](https://pytorch.org/) (with MPS support recommended for Mac users)
- Hugging Face `transformers`, `datasets`, `accelerate`
- `wikipedia-api`

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/encyclopedia-llm.git
   cd encyclopedia-llm
   ```

2. Create a virtual environment and activate it:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Fetching Data
To download articles from Wikipedia (defaults to the "Space exploration" category):
```bash
python fetch_data.py
```
This will create a `data/` directory containing the raw JSON and the processed `encyclopedia.txt`.

### 2. Training the Model
To fine-tune the `distilgpt2` model on the downloaded data:
```bash
python train.py
```
This will train the model over 3 epochs and save the resulting weights to a `models/encyclopedia-model/` directory.

### 3. Chatting with the Model
Once training is complete, start the interactive chat interface:
```bash
python chat.py
```
Type your questions related to the training data and see the model's generated responses!

## Limitations

The base `distilgpt2` model is very small (~82M parameters). While it is excellent for demonstrating the pipeline and training process locally without expensive GPUs, its responses may sometimes be disjointed compared to massive billion-parameter models. 

For more coherent results, consider modifying `train.py` to use a larger base model like `TinyLlama` or `Qwen1.5-1.8B`, provided your hardware has sufficient memory.

## License

MIT
