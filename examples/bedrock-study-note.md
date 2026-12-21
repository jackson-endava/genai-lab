# Bedrock Study Note

Original text for this lab, not AWS documentation.

## Knowledge Bases and Vector Stores

Amazon Bedrock Knowledge Bases use a vector store to index and retrieve document embeddings. A retrieval request uses a query embedding to find related passages.

## Model Inference

Amazon Bedrock model inference returns output from a selected foundation model. For grounded generation, the model can use retrieved passages as context.