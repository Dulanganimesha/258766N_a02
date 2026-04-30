import os
import Question1
import Question2
import Question3

def main():
    input_dir = 'Input'
    output_dir = 'Output'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("Starting Digital Image Processing Assignment...")

    Question1.run_q1(os.path.join(input_dir, 'lines.csv'), output_dir)
    Question2.run_q2(os.path.join(input_dir, 'earrings.jpg'), output_dir)

    Question3.run_q3(
        os.path.join(input_dir, 'c1.jpg'),
        os.path.join(input_dir, 'c2.jpg'),
        output_dir
    )

    print("\nAll tasks completed successfully. Results are in the 'Output/' folder.")

if __name__ == "__main__":
    main()