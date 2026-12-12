from booknlp.english.english_booknlp import EnglishBookNLP

model_params = {
    "pipeline": "entity,quote,coref",
    "model": "big",
    "modern_qa": True,   # Uses ModernBookNLP's Joint scoring model
    "direct_qa": False,   # Set to True only if you want Direct scoring instead
    "pronominalCorefOnly": True
}

booknlp = EnglishBookNLP(model_params)

input_file = "/Users/marcel/VoxNovel/Working_files/Book/Chapter_Book.txt"
output_directory = "/Users/marcel/VoxNovel/Working_files/Book_v3/"
book_id = "Book"

booknlp.process(input_file, output_directory, book_id)
