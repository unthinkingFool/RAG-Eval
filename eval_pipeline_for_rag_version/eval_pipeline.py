from golden_dataset_answers import golden_dataset_answer_generation
from eval_metrices_for_rag import eval_metrices
from evaluation_summary import summary

from config import config

def main():

    golden_dataset_answer_generation()
    eval_metrices()
    summary()
    print(f"""Done evaluating for version : {config["version"]}""")

if __name__=="__main__":
    main()