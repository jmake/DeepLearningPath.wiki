# LLMs
Large language models (LLMs) are deep neural network models. 
They ushered in a new era for Natural Language Processing (NLP). 

![image](https://github.com/user-attachments/assets/912e4b1d-9664-4142-9cac-00c5067ca07d)


An LLM, a large language model, is a neural network designed to
understand, generate, and respond to human-like text. 

Since LLMs are capable of generating text, LLMs are also often referred to
as a form of generative artificial intelligence (AI), often abbreviated as
generative AI or GenAI.


LLMs utilize an architecture called the transformer 
which allows them to pay selective attention to different parts of
the input.


The general process of creating an LLM includes pretraining and finetuning. 

This first training stage of an LLM is also known as pretraining, 
creating an initial pretrained LLM, often called a base or **foundation model**. 

Pretrained model serves as a **foundational** resource that can be further refined through finetuning

The two most popular categories of finetuning LLMs include instructionfinetuning and finetuning for classification tasks.


Most modern LLMs rely on the **transformer architecture**. 
The transformer architecture consists of two submodules, an encoder and a decoder. 

For example, in a translation task, the encoder would encode the text from the
source language into vectors, and the decoder would decode these vectors to
generate text in the target language. 

Both the encoder and decoder consist of
many layers connected by a so-called self-attention mechanism. 

The encoder module processes the
input text and encodes it into a series of numerical representations or vectors
that capture the contextual information of the input



## Generative Pretrained Transformer (GPT)

The next-word prediction task is a form of self-supervised learning, which is a form of self-labeling. 

![image](https://github.com/user-attachments/assets/df58236b-3d80-4c10-b9e4-0c763759872f)


In GPT, each new word is chosen based on the sequence that precedes it, 
Since decoder-style models like GPT generate text by
predicting text one word at a time, they are considered a type of
autoregressive model. 








