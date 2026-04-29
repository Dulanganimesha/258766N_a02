import os
import Question1
import Question2

def main():
    # Setup directories
    input_dir = 'Input'
    output_dir = 'Output'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("Starting Digital Image Processing Assignment...")

    # Execute each question module
    Question1.run_q1(os.path.join(input_dir, 'lines.csv'), output_dir)
    Question2.run_q2(os.path.join(input_dir, 'earrings.jpg'), output_dir)
    print("\nAll tasks completed successfully. Results are in the 'output/' folder.")

if __name__ == "__main__":
    main()