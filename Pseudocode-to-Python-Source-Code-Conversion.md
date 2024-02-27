Pseudocode is a detailed description of what an algorithm must do. In this project, we leverage **Large Language Models (LLMs)** to perform the translation of pseudocode to source code. 

# LARGE LANGUAGE MODELS

We all are familiar with ChatGPT. Right?  
Well! Then guess what it stands for.  

Yes...you got it right! It is Chat Generative Pre-Trained Transformer. ChatGPT is basically a Large Language Model. Let's dive into what Large Language Models are!

Large Language Models are instances of foundation models trained on enormous amount of data. The are basically trained to operate on text or text-like things. The data on which they are trained can be terabytes of data, for example, GPT-3 which is trained on 45 TeraBytes of data with 175 billion parameters. Parameters refers to the features that the model can adjust according to what it learns. 

Let's break down a Large Language Model into three steps:
* Data
* Architecture
* Training

LLMs follow the **Transformer** architecture. Unlike neural networks, transformers are Sequence-to-Sequence Learning models. Training these models on such large amount of data equips the model to perform various text-related tasks such as text generation, prediction, conversion etc. Large Language Models can be fine-tuned on task-specific datasets to perform specific tasks such as summarization, code-generation etc.
## TRANSFORMERS

Transformers, as the name suggests, transforms a sentence into another. Confused? What would you do if you want to convert an English sentence to German? The answer is right there, use Transformers.  Does a transformer do individual conversion of words to German? Absolutely not! That does not make any sense at all. Here is where the encoder-decoder architecture of a transformer comes into play.

Encoder works on the input sequence and decoder works on the output sequence. Wait! Did I just say a sequence? Yes, it works on sequences. The encoder takes input sequences, understands the relationships between the words and produces the output. The decoder works on this output to convert then to the German language.

Transformers undergo semi-supervised learning. It means that they undergo unsupervised training in a large unlabeled dataset and we then fine-tune them through supervised training to perform tasks specifically. Unlike Recurrent Neural Networks that process sequential data in a specified order, transformers have an attention mechanism that allows us to perform tasks in any order. They understand the context of the data and therefore can perform a wide variety of tasks.
# MISTRAL 7B

Mistral 7b is a 7 billion parameter model developed by the Mistral AI. It is much smaller than the existing llm models but outperforms them in many benchmarks. I was surprised to know that it comes close to 13 billion models like ChatGPT.

Sounds interesting, right?  

The major features that enables it to do this are:

* Sliding Window Attention (SWA)
* K V Cache with Rolling-buffer Cache
* Prefill and Chunking

As a pre-requisite before continuing this article for getting an introduction to key, query and value matrices and the self-attention mechanism.  
[Click here](https://medium.com/@jinoo/a-simple-example-of-attention-masking-in-transformer-decoder-a6c66757bc7d)

## Sliding Window Attention

Well, this is something that confused me a lot. Let me break it down so that you can understand it better. Before we dive into the topic, we need to understand the concept of self-attention.

We know that a transformer generate tokens on receiving an input sentence. Let's consider a sentence: **The cat is on a chair.**. Now the mistral 7b produces tokens. For the time being, let's assume that each word in the input sequence is a token. I am adding the architecture of Mistral 7b for reference.  

![tvm](https://github.com/annawilson123/pseudocode-to-sourcecode/assets/125397700/4ad56e04-0060-4773-b603-0ebf4c2a2d25)

We have two matrices, key matrix and query matrix, which are indexed by these corresponding tokens. In mistral 7b, each token can be represented in 4096 dimensions. So, in this case, the key and query matrices have 6 rows and 4096 columns. Query matrix is multiplied with the transpose of the key matrix. The resulting matrix is a 6X6 matrix with values. We apply causal mask over this matrix so that each token depends only on the tokens previous to it (auto-regressive model). Now we apply a softmax function over this so that all values with negative infinity are converted to zero and the values are modified so that the row values sums up to one. Resulting values are the attention of each token. This is called self-attention. In self-attention, the key matrix, query matrix and the value matrix are all the same. 

Hope it's clear till now.

Now the same concept applies to sliding window attention except that we have a fixed sized window in the latter case. Each token depends only on the pervious tokens which are within the window size. All other values will be set to negative infinity. We apply causal mask over this matrix and then we apply the sliding window attention and softmax activation function. This output is multiplied with the value matrix to generate the attention matrix. In this sliding window attention mechanism, the encoder layers are stacked one over the other. Hence the first layer will produce a sequence of tokens which are related to each other. This output is fed to the second encoder layer. We follow the same attention mechanism as in the first case, except that our value matrix will be indexed with the output tokens of the previous layer allowing us to consider a greater number of tokens. In mistral 7b, we have 32 layers stacked one over the other. 

Still confused? Do check out the link below.  

[Click me to crack sliding window attention](https://www.youtube.com/watch?v=UiX8K-xBUpE)

## KV Cache with Rolling Buffer Cache

To understand this concept, we need to understand how the Mistral 7b performs the next token prediction task. This task is accomplished in two steps:
* Training
* Inference

### Training

The model will be trained in such a way that it learns a mapping between the input and the output.  
Suppose we have a sentence, **The sky is blue**. We provide this sentence as the input with the [SOS] token appended to it. So, our input will be

**Input:**[SOS] The sky is blue

We will have an output which is exactly the same as this input sequence. The output will therefore be,

**Target:** The sky is blue [EOS]

When we feed each token from the input, the model will produce each token of the output.  
For example,  
input=[SOS], Target=The  
input=[SOS] The, Target=The sky  
input=[SOS] The sky, Target=The sky is  
input=[SOS] The sky is, Target=The sky is blue  
input=[SOS] The sky is blue, Target=The sky is blue [EOS]  

We train the model with this input and target, we calculate loss using cross entropy loss and we perform back propagation and that's it.

### Inference

When we do the inference, we consider timestamps.  
At T=1, we feed the model with the first token '[SOS]' and the model produce the token 'The' as output. Now we take this output token and append it to the input. Therefore, the process continues like this.  
T=1,input=[SOS], Target=The  
T=2,input=[SOS] The, Target=The sky  
T=3,input=[SOS] The sky, Target=The sky is  
T=4,input=[SOS] The sky is, Target=The sky is blue  
T=5,input=[SOS] The sky is blue, Target=The sky is blue [EOS]  

But here, we find a problem. We are only interested in the last token produced in the output in each timestamp. We have to avoid producing all the tokens from the beginning in the output as it requires more computations. Is there a way to do that? Yes, it's here that we implement the KV Cache.  

We implement KV cache as producing output tokens from the beginning will take more time and lead to slow inference. Hence, we will take one input token at a time, calculate the logit and provide it to the linear and soft-max layers to produce the output token. This output token is taken and appended to the key and value matrix. Now our query becomes, this token of interest only. This process helps us to solve the problem of slow inference.

The Rolling buffer cache is used to remove the unwanted tokens. The Rolling-buffer cache has a fixed size of 4, in which the input prompt is stored. When the fifth word in the prompt arrives, it gets stored as the first item in the buffer. But, as we want to preserve the order of the tokens, we unroll the buffer and thereby preserves memory.  

## Pre-fill and Chunking

The KV Cache will have a fixed size equal to the sliding window size. We pre-fill the KV cache with the specified length of tokens from our input prompt and calculate the attention mask. When we load the next set of prompt we calculate the attention using the current chunk and the incoming chunk as keys and values while only the current value of the KV cache as the query. Basically, we divide the input prompt into chunks and then calculate the attention.

Hope the dots are getting connected now.  

## Model Sharding

I know this is a pretty new word for you, but don't worry! We are here to learn, just like our Mistral 7b.

We already discussed that the Mistral 7b has 32 encoder layers. Can such a large model fit into a single GPU? Obviously not. Therefore, we can divide the model into a group of layers and place this group of layers in a single GPU. This technique is known as model sharding.  In the case of Mistral 7b, we can use 4 GPUs to divide the 32 encoder layers. But this pipeline won't work efficiently as only a single GPU is working at a time. 

I know this is a large topic and concept to deal with, but Mistral 7b is much more than this. Nevertheless, let's stop for now and let's live into the fine-tuning part which will be pretty exciting! Also, [don't miss this](https://github.com/hkproj/mistral-llm-notes/tree/main). It can be a great reference material.

See you soon!