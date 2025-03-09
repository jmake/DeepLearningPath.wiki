## Training 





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


## A.5. Byte pair encoding (BPE)

In short, BPE builds its vocabulary by iteratively merging frequent
characters into subwords and frequent subwords into words. 


BPE tokenizers break down unknown words into subwords and individual
characters. This way, a BPE tokenizer can parse any word and doesn't need to replace unknown
words with special tokens, such as <|unk|>. 

![image](https://github.com/user-attachments/assets/9b40d6f8-e108-457f-810d-f3c52db57a4c)


## A.6. Input-target pairs 

The LLM's prediction task, predict the next word that follows an input block. 

![image](https://github.com/user-attachments/assets/039fa922-cb13-4aa3-a845-3f9ab79a893a)

One of the easiest and most intuitive ways to create the input-target pairs for
the next-word prediction task is to create two variables, x and y, where x
contains the input tokens and y contains the targets. 


## A.7. Inputs and targets as tensors
we are interested in returning two tensors: 
an input tensor containing the text that the LLM sees and 
a target tensor that includes the targets for the LLM to predict

To implement efficient data loaders, we collect the inputs in a tensor, x, where each
row represents one input context. A second tensor, y, contains the corresponding prediction
targets (next words), which are created by shifting the input by one position.

![image](https://github.com/user-attachments/assets/cb81fe36-2edc-48d8-861e-ae46bcc9a8a1)

For the efficient data loader implementation, 
use PyTorch's built-in Dataset and DataLoader classes.


## A.7. Creating token embeddings vectors
 
A **continuous vector representation**, or embedding, 
is necessary since GPT like LLMs are 
_deep neural networks trained with the backpropagation algorithm_. 


An **embedding layer** is essentially a look-up operation that retrieves rows
from the embedding layer's weight matrix via a token ID.

(Because the
embedding layer is just a more efficient implementation equivalent to the
one-hot encoding and matrix-multiplication approach, it can be seen as a
neural network layer that can be optimized via backpropagation).

![image](https://github.com/user-attachments/assets/a4469593-5b26-410b-955f-1dc2183776e4)

Note: more realistic and useful embedding
sizes and encode the input tokens into a 256-dimensional vector
representation, _the original GPT-3 model used an embedding size of 12,288 dimensions_. 


The embedding layer converts a token ID into the same vector representation
regardless of where it is located in the input sequence. For example, the token ID 5, whether it's
in the first or third position in the token ID input vector, will result in the same embedding
vector: Token $5$ (_over_ world), vector $[-2.8400, -0.7849, -1.4096]$. 


## A.8. Encoding word positions
since the self-attention
mechanism of LLMs itself is also position-agnostic, it is helpful to inject
additional position information into the LLM.

The emphasis of **relative positional embeddings** is on the relative position or 
**distance between tokens**. 



## A.9. Summary

As part of the input processing pipeline, input text is first broken up into individual
tokens. These tokens are then converted into token IDs using a vocabulary. The token IDs are
converted into embedding vectors to which positional embeddings of a similar size are added,
resulting in input embeddings that are used as input for the main LLM layers


![image](https://github.com/user-attachments/assets/938a6984-9666-4679-8e20-9a5a88896b99)



## B.1. Self-attention mechanism (scaled-dot product attention) 

**Self-attention** is a mechanism in **transformers** that is used to compute more efficient
input representations by allowing each position in a sequence to interact with and weigh the
importance of all other positions within the same sequence. 

In self-attention, our goal is to calculate **context vectors** 
for each element in the input sequence
(A context vector can be interpreted as an enriched embedding vector). 

In the first step of the self-attention mechanism with trainable weight matrices, we
compute query (q), key (k), and value (v) vectors for input elements x.
The query vector $q$ is obtained
via matrix multiplication between the input $x$ and the weight matrix $W_q$. 
Similarly, we obtain
the key and value vectors via matrix multiplication involving the weight matrices $W_k$ and $W_v$. 

![image](https://github.com/user-attachments/assets/375cd418-3289-4a14-9e44-9f976ebb137c)

In self-attention, 
(1) we transform the input vectors in the input matrix $X$ 
with the three weight matrices, $Wq$, $Wk$, and $Wv$. 

Then, 
(2) we compute the attention weight matrix based on the
resulting queries (Q) and keys (K). 
Using the attention weights and values (V), we then compute the context vectors (Z). 
(For visual clarity, we focus on a single input text with n tokens in this
figure, not a batch of multiple inputs. Consequently, the 3D input tensor is simplified to a 2D
matrix in this context. This approach allows for a more straightforward visualization and
understanding of the processes involved.)

![image](https://github.com/user-attachments/assets/3abc5a92-4627-40dd-932c-97d5e7be386b)

self-attention involves the trainable weight matrices
$Wq$, $Wk$, and $Wv$. 
These matrices transform input data into queries, keys, and
values, which are crucial components of the attention mechanism.
As the model is exposed to more data during training, it adjusts these trainable weights. 




(A **dot product** is a measure of similarity because it quantifies how much two vectors are aligned)


## B.2. multi-head attention mechanism



# Generative Pretrained Transformer Architecture

LLMs, such as GPT, are large deep neural network architectures designed to generate new text one word (or token) at a time. 

Steps : 
1. input tokenization, embedding, and context vectors, 
2. masked multi-head attention module, and 
3. transformer blocks

## Transformer block pieces

An illustration of a transformer block. 
The bottom of the diagram shows input tokens
that have been embedded into 768-dimensional vectors. Each row corresponds to one token's
vector representation. The outputs of the transformer block are vectors of the same dimension as
the input, which can then be fed into subsequent layers in an LLM

![image](https://github.com/user-attachments/assets/4695b54e-451d-4d2f-920a-07a5a7ce1f74)


In a **neural network layer** that is represented by a 2,048x2,048-
dimensional matrix (or tensor) of weights, 
each element of this matrix is a
**parameter** (4,194,304 total). 

GPT-2 has **1.5 billion**? parameters and **GPT-3 175 billion**?.
For **GPT-2 small**, the memory requirements for the **163 million parameters** ? 
the odel object, by assuming each parameter is a 32-bit
float taking up **4 bytes**, is **621.83 MB**, 
illustrating the relatively large storage capacity required to
accommodate even relatively small LLMs. 


1. **Layer Normalization**. 
The main idea behind is to adjust the activations
(outputs) of a neural network layer to have a mean of 0 and a variance of 1,
also known as **unit variance**. 

(Since layer normalization normalizes each input
independently of the batch size, it offers more flexibility and stability in these
scenarios) 

2. **GELU activations** in LLMs, 
several other activation functions are
employed beyond the traditional ReLU. Two notable examples are GELU
(Gaussian Error Linear Unit) and SwiGLU (Sigmoid-Weighted Linear Unit)

ReLU is a piecewise linear function that outputs the input directly if it is positive; otherwise, it outputs zero.

GELU is a smooth, non-linear function that approximates ReLU but with a non-zero gradient for negative values


3. **feed forward module**

4. **Shortcut connections** 
are important for overcoming the
limitations posed by the vanishing gradient problem in deep neural networks.



## Transformer block

The idea is that the **self-attention mechanism** 
(in the multi-head attention
block) 
_identifies_ and _analyzes_ **relationships between elements** in the inputsequence. 

In contrast, the feed **forward network** _modifies_ the data
_individually_ at each position. 


## GPT model architecture

Flow of data, starting from the bottom, tokenized text is first converted into token
embeddings, which are then augmented with positional embeddings. This combined information
forms a tensor that is passed through a series of transformer blocks shown in the center (each
containing multi-head attention and feed forward neural network layers with dropout and layer
normalization), which are stacked on top of each other and repeated 12 times.

![image](https://github.com/user-attachments/assets/b818887a-cf86-4701-8b84-62512754ebeb)


## Generating text
**greedy decoding**  the model generates **the most likely next token**. 



