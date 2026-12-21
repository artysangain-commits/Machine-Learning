import load_data, plot_data, preprocess, train_model, evaluate_model

def main():
    for title, step in [("1. Load and summarize",load_data.main),("2. Explore data",plot_data.main),
                        ("3. Clean and split",preprocess.main),("4. Train baseline and tune",train_model.main),
                        ("5. Evaluate on held-out test set",evaluate_model.main)]:
        print("\n"+"="*60+"\n"+title+"\n"+"="*60)
        step()
    print("\nComplete. See result_csv/ and result_plot/.")

if __name__ == "__main__": main()
