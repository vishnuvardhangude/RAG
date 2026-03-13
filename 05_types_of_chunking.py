import os
from langchain_text_splitters import CharacterTextSplitter;
from langchain_text_splitters import RecursiveCharacterTextSplitter;
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

google_text= """
Google's initial public offering (IPO) took place on August 19, 2004. At IPO, the company offered
19,605,052 shares at a price of $85 per share.[68][69] 

The sale of $1.67 billion gave Google a market capitalization of more than $23 billion.[72] 

Microsoft Corporation is an American multinational Microsoft Corporation corporation and technology conglomerate headquartered in Redmond, Washington.[2] Founded in 1975, the company became influential in the rise of personal computers through software like Windows, and the company has since expanded to Internet Logo used since 2012 services, cloud computing, video gaming and other fields. Microsoft is the largest software maker, one of the most valuable public U.S. companies,[a] and one of the most valuable brands globally.


Originally focused on GPUs for video gaming, Nvidia
broadened their use into other markets, including
artificial intelligence (AI), professional visualization,
and supercomputing. The company's product lines
include GeForce GPUs for gaming and creative
workloads, and professional GPUs for edge Headquarters in Santa Clara, California, in 2023
computing, scientific research, and industrial
applications. As of the first quarter of 2025, Nvidia Company Public

held a 92% share of the discrete desktop and laptop type

GPU market.[7][8] Traded as Nasdaq: NVDA 

Tesla's Q3 Results
Tesla reported record revenue of $25.2B in Q3 2024.
The company exceeded analyst expectations by 15%.
Revenue growth was driven by strong vehicle deliveries.

Model Y Performance  
The Model Y became the best-selling vehicle globally, with 350,000 units sold.
Customer satisfaction ratings reached an all-time high of 96%.
Model Y now represents 60% of Tesla's total vehicle sales.

Production Challenges
Supply chain issues caused a 12% increase in production costs.
Tesla is working to diversify its supplier base.
New manufacturing techniques are being implemented to reduce costs.
"""


def charTextSplit(txt):
    text_splitter = CharacterTextSplitter(
        chunk_size=100, 
        chunk_overlap=0,
        separator= " "
    )
    
    charSplitChunks = text_splitter.split_text(txt)
    
    for i, chunk in enumerate(charSplitChunks, 1):
        print(f"Chunk {i}: ({len(chunk)} chars)")
        print()
    
def recursiveTextSplit(txt):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100, 
        chunk_overlap=0,
        separators=["\n\n", "\n", ". ", " ", ""],  # Multiple separators
    )

    recursiveSplitChunks = text_splitter.split_text(txt)
    
    for i, chunk in enumerate(recursiveSplitChunks, 1):
        print(f"Chunk {i}: ({len(chunk)} chars)")
        print(f'"{chunk}')
        print()
        
def semanticTextSplit(txt):
    
    text_splitter = SemanticChunker(
        embeddings=OpenAIEmbeddings(),
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=70
    )
    
    chunks = text_splitter.split_text(txt);
    
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i}: ({len(chunk)} chars)")
        print(f'"{chunk}')
        print()
        
        
def main():
    print("main method")
    
    # charTextSplit(google_text)
    # recursiveTextSplit(google_text)    
    semanticTextSplit(google_text)
    
    #1. TextSPlitter
    

if __name__ == "__main__":
    main()