from rag_chain import build_chain

def main():
    chain = build_chain()

    question = input("Co zmienić w repo? > ")

    result = chain.invoke({
        "question": question
    })

    print(result["answer"])

if __name__ == "__main__":
    main()
