# MLFlow 

**MLFlow** is an API that allows you to integrate MLOps principles
into your projects with minimal changes made to existing code

![image](https://github.com/user-attachments/assets/8debe562-56ed-499c-9de3-dfdf83d6465b)



# Deploying in AWS
### Steps to Configure and Deploy MLFlow Models on AWS

1. Configuring AWS  
- Set up an S3 bucket to store `mlruns` folders.  
- Build a Docker container as defined by MLFlow.  
- Push the container to AWS ECR (Elastic Container Registry).  

2. Deploying a Model to **SageMaker**  
- Use MLFlow’s SageMaker module to push the model.  
- SageMaker creates an endpoint using the Docker image from ECR.  

3. Making Predictions  
- Use Boto3 to send queries to the model and receive predictions.  

4. Switching Models  
- MLFlow allows replacing an existing deployed model with a new one.  
- SageMaker updates the endpoint accordingly.  

5. Removing the Deployed Model  
- MLFlow provides functionality to delete the model and endpoint.  
- This prevents unnecessary charges from an active endpoint.  











