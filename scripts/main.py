if __name__ == "__main__":
    from src.logging_config import setup_logging
    setup_logging()  # Always first!
    
    # Now safe to import and run
    from src.UI.MarkdownProjectGUI import MarkdownProjectGUI
    import tkinter as tk
    
    root = tk.Tk()
    app = MarkdownProjectGUI(root)

    root.mainloop()
