# WhatsApp Chat Sentiment Analysis

Reads an exported WhatsApp chat and labels every message positive, negative or neutral using VADER.

## How it works

1. Regular expressions split the export into date, time, author and message. Multi-line messages are joined; system notices and media placeholders are skipped.
2. VADER scores each message, and its compound score decides the label (0.05 and above is positive, -0.05 and below is negative).
3. The results are saved as a CSV file, a bar chart and a word cloud.

## Run it

```bash
pip install -r requirements.txt
python sentiment_analysis.py sample_chat.txt
```

Results are saved in the `output` folder. `sample_chat.txt` is an invented conversation.

To use your own chat, open it in WhatsApp on Android, choose **Export chat** without media, and pass the `.txt` file to the script. Real chats contain other people's messages, so `.gitignore` keeps other `.txt` files out of the repository.

## Limitations

- VADER is built for English, so Hindi and Hinglish messages are often marked neutral.
- It supports the Android export format, `05/12/2022, 4:21 pm - Name: message`.

## Background and credits

Started as a four-person B.Tech group project at Galgotias University in 2022-23. The original code followed Aman Kharwal's public WhatsApp sentiment analysis tutorial ([parser](https://gist.github.com/amankharwal/3d19b1fddb94c43f4ebeb1c9232f5721), [DataFrame step](https://gist.github.com/amankharwal/b2e2d9eb30e3cf2f81afdea1755647bd)). This version rewrites the parser to handle messages that contain colons or links, labels every message, and adds charts and CSV output.
