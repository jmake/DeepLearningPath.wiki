# Stage A: Building an LLM

## A.1. Word embeddings 

Deep learning models cannot process data formats like video, audio, and text in their raw form. 

The concept of converting data into a vector format is often referred to as **embedding**.


![image](https://github.com/user-attachments/assets/f3c0fa76-bb7e-4597-9b6f-47055fdd2e3a)

The primary purpose of embeddings is to convert non-numeric data into a format that neural networks can process. 


Example, If word embeddings are two-dimensional, we can plot them in a two-dimensional
scatterplot for visualization purposes as shown here. When using word embedding techniques,
such as Word2Vec, words corresponding to similar concepts often appear close to each other in
the embedding space. For instance, different types of birds appear closer to each other in the
embedding space compared to countries and cities.

![image](https://github.com/user-attachments/assets/85eed6f1-4c02-4a18-b08d-6164d596bf28)



## Retrieval-augmented generation
While word embeddings are the most common form of text embedding, 
there are also embeddings for sentences, paragraphs, or whole documents.
Sentence or paragraph embeddings are popular choices for retrievalaugmented generation. 
Retrieval-augmented generation combines generation
(like producing text) with retrieval 
(like searching an external knowledge base) 
to pull relevant information when generating text. 


## A.2. Tokenizing text 

This section covers how we split input text into individual tokens, a required
preprocessing step for creating embeddings for an LLM.

![image](https://github.com/user-attachments/assets/8690fbd1-ac72-4c2b-a1f5-8642886fcb24)


## A.3. Converting tokens into token IDs 

In this section, we will convert tokens from a Python
string to an integer representation to produce the so-called token IDs. 

To map the previously generated tokens into token IDs, we have to build a
so-called vocabulary first. 

This vocabulary defines how we map each unique word and special character to a unique integer.

![image](https://github.com/user-attachments/assets/ba037d41-9037-4c11-825d-3563fe96606e)


Tokenizer implementations share two common methods: an encode method and a
decode method. The encode method takes in the sample text, splits it into individual tokens, and
converts the tokens into token IDs via the vocabulary. The decode method takes in token IDs,
converts them back into text tokens, and concatenates the text tokens into natural text


![image](https://github.com/user-attachments/assets/91583e48-320e-48be-968c-f6cfb3d5f626)


By adding special tokens to a vocabulary It is possible to deal with certain contexts. 
For instance, we add an <|unk|> token to represent new and unknown words that were not part of the training
data and thus not part of the existing vocabulary. 
Furthermore, we add an <|endoftext|> token that we can use to separate two unrelated text sources.

![image](https://github.com/user-attachments/assets/c75876e5-a959-42df-9c0d-29ee32914eca)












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


## Building a large language model

The stages of building LLMs covered in this book include implementing the LLM
architecture and data preparation process, pretraining an LLM to create a foundation model,
and finetuning the foundation model to become a personal assistant or text classifier

![image](https://github.com/user-attachments/assets/7eb0fed0-af16-4776-9da7-8d87ceba4a59)






