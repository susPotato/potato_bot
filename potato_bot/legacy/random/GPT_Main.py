import socket
import os
import sys
import openai
from openai import OpenAI
import concurrent.futures


client = openai.OpenAI(api_key="potato")
def GPT(RecvMsg):
    messages = [
        {"role": "system", "content": "ユーザからの入力に対して雑談的な返答をする。"},
        {"role": "user", "content": RecvMsg.replace("GPTCmd", "")}
    ]
    try:
        response = client.chat.completions.create(
            # スピードを重視するため、より高速な gpt-4.1-nano を使用します
            model="gpt-4.1-nano",
            messages=messages,
            temperature=0.7, # 応答の多様性を少し持たせる
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"An error occurred during API call: {e}")
        return None

def receive_messages(s, buffer_size):
    all_messages = ""
    while True:
        RecvMsg = s.recv(buffer_size).decode("utf-8").replace("\n", "").replace("result:", "")
        if len(RecvMsg) > 0:
            all_messages += RecvMsg
            all_messages.replace("えっと", "").replace("ますです", "ます").replace("ですです", "です").replace("そうですね", "")
            print(RecvMsg)
        if "GPTCmd" in RecvMsg:
            all_messages.replace("GPTCmd", "").replace("以上です", "")
            break
        if "GPTReset" in RecvMsg:
            all_messages = ""

    return all_messages.replace("GPTCmd", "")


def connect_socket():
    global s
    portNum_client = 11000

    host_name = socket.gethostname()
    ipAddress_client = socket.gethostbyname(host_name)

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((ipAddress_client, portNum_client))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    name = "GPT"
    init_message = "name;" + name + "\n"
    s.send(init_message.encode())
    print("Connected to " + ipAddress_client)


def main():
    connect_socket()
    buffer_size = 1024

    #Register
    name = "GPT"
    init_message = "name;" + name + "\n"
    s.send(init_message.encode())

    print("start!")

    #Receive messages
    while True:
        RecvMsg = receive_messages(s, buffer_size)
        if 0 < len(RecvMsg) and len(RecvMsg) < 1000:
            RecvMsg.replace("GPTCmd", "")
            print("RecvMsg: " + RecvMsg)
            GPTMsg = GPT(RecvMsg)
            print("GPTMsg: " + GPTMsg)
            print("------")
            print("------")
            if GPTMsg is not None:
                SendMsg = "sota;say:"  + GPTMsg + ":rate=10:pitch=13:intonation=13" + "\n"
                s.send(SendMsg.encode())

                SendMsg = "sota;addAction:requestMessage:sh;end_gpt" + "\n"
                s.send(SendMsg.encode())

            else:
                SendMsg = "sota;say:そうだったんですね:rate=10:pitch=13:intonation=13" + "\n"
                s.send(SendMsg.encode())
                print("An error occurred during the GPT call.")

                SendMsg = "sota;addAction:requestMessage:sh;end_gpt" + "\n"
                s.send(SendMsg.encode())
        else:
            SendMsg = "sota;say:そうだったんですね:rate=10:pitch=13:intonation=13" + "\n"
            s.send(SendMsg.encode())
            print("文字数が多いためGPTで生成しませんでした。")

            SendMsg = "sota;addAction:requestMessage:sh;end_gpt" + "\n"
            s.send(SendMsg.encode())

        print("SendMsg: " + SendMsg)
        print("------")
        print("------")

    s.close()

    return

if __name__ == "__main__":
    main()
