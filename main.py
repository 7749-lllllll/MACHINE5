from src.train import main as train_main
from src.evaluate import main as evaluate_main


def main():
    print("=== 实验五任务B：训练与对照 ===")
    train_main()
    print("=== 生成任务B报告 ===")
    evaluate_main()


if __name__ == "__main__":
    main()
