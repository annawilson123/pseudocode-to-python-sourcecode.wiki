Hey! Doing Good?
Let's continue our studies.

In our previous lesson, we learned about Mistral 7b. Hope you are clear that Mistral 7b is specialized in text generation. But we want it to generate code. How is that possible? This is where fine-tuning comes in.

Wait! Don't be so excited. We have to look at some terminologies right now. [Take a look.](https://towardsdatascience.com/neurons-activation-functions-back-propagation-epoch-gradient-descent-what-are-these-c80349c6c452)

Before we dive into our topic, we need to understand the memory requirement of an LLM, especially a 7 billion parameter model. The core components that take up memory for an LLM are:
* Weights
* Gradients
* Optimizer state
* Activations
* Temporary buffer  

### Weights  
It is a parameter which is defined at 32 bit precision. This consumes 4 bytes of memory. So a 7 billion parameter model will consume 7b*4 28 GB memory. 

### Gradients
I guess you have read the above article. If you have, then you might have understood what gradients are. In our model, for each weight, we have one gradient that is calculated during back-propagation. This will also take up 28 GB memory.

### Optimizer state  
Optimizer defines how to update the weights to minimize the loss function. It is basically an algorithm. The gradient descent, stochastic gradient descent etc are all optimizers. But here we are using another one which is called the Adam Optimizer. It stands for Adaptive Moment Estimation. You can read more about adam [here](https://towardsdatascience.com/the-math-behind-adam-optimizer-c41407efe59b). The speciality of Adam optimizer is that it depends on the history of gradients also to choose the update for each parameter.

Now, Adam optimizer contains two variables and assume that they are also of 32 bit precision. Then this requires 28*2= 56 GB.

### Activations

The memory requirement of activations can be calculated by the formula.

![hello](https://miro.medium.com/v2/resize:fit:640/format:webp/1*cYRqVjs15Jm55F2vmZR6sw.png)

where memory consumed by activations depends on multiple variables — batch size(b), sequence length(s), #attention heads(a), #hidden layers & #dimension in hidden layers(h). The activations will take approximately 3 GB of memory.

Considering all these, the total training time memory requirement will be approximately 115 GB. This huge memory requirement is not feasible. Hence we are introducing new methods to optimize our core components.  

## Optimized Core Components  

### Weights  

We use a technique called quantization to reduce the memory requirement of weights. Instead of using the 32 bit precision, we can store them using the 8 bit or 4 bit precision. We can de-quantize them to 32 bit precision during fine-tuning. If we are using 4 bit precision, the memory requirement will significantly reduce from 28 GB to 3.5 GB of RAM. Using 4 bit quantization poses significant advantage. During 4 bit quantization, the parameters which are not needed for fine-tuning are also scaled up to 32 bit precision during training and scaled back to lower precision during storage. This helps the trainable parameters to learn from their surroundings as well keeping the memory footprint still low.

Have any queries left? [Hope this helps.](https://medium.com/@siddharth.vij10/fine-tune-mistral-7b-using-ubers-ludwig-on-free-google-collab-account-quantization-and-lora-ac19b62811ea)  

### PEFT  

PEFT stands for parameter efficient fine-tuning. Oversimplifying, it can be seen as freezing the parameters of all layers except the last few and training it on a small dataset which satisfies our requirement. PEFT is accomplished using Quantization and Lora. LoRA or Low rank Adaption is a technique which uses SVD (Singular Value Decomposition) to decompose high rank matrices into a combination of low rank matrices. This is carries out in the attention layer of the transformer model. The parameters of these low rank matrices are then optimized for the training process. It helps to give more importance to the features which are important for the task. It is a sort of dimensionality reduction technique.

[Read More About PEFT here.](https://medium.com/@siddharth.vij10/llm-gpt-fine-tuning-peft-lora-quantization-92b9ef357986)

## SFTT Trainer  

SFT or Supervised Fine-Tuning is a method of fine-tuning a pre-trained LLM for a specific task. In huggingface, we have a library called trl or Transformer Reinforcement Learning. The SFTTrainer class inherits from the Trainer class of the Transformers Library. The functionalities are similar to the Trainer class but SFTT Trainer supports PEFT and batch packing. We have already seen PEFT above. Batch Packing is a process of combining our prompts into a single batch. We may have prompts of various lengths given to the LLM simultaneously. Instead of using tokenizer to add padding tokens to make them the same length, SFTTrainer can pack them into a batch. EoS token will be added to the end of each token to differentiate the prompts. 

[Credits](https://medium.com/mantisnlp/supervised-fine-tuning-customizing-llms-a2c1edbf22c3)  
  

[Don't miss to watch this video too](https://www.youtube.com/watch?v=6DGYj1EEWOw)

Thank you for reading. It was great spending time with you. See u soon!

    




