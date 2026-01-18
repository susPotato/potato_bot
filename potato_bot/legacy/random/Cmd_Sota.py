from tkinter import *
import socket
import time

def clear_buttons(buttons):
    for btn in buttons:
        btn.pack_forget()

def show_buttons(buttons):
    for btn in buttons:
        btn.pack(side=LEFT)

def send_reset_command():
    send_command("sh;reset\n")
    clear_buttons(theme_buttons + hello_buttons)
    for btn in theme_buttons + hello_buttons:
        btn.pack_forget() # すべてのボタンを非表示にする
    for btn in theme_buttons:
        btn.config(state=NORMAL, relief=RAISED)
    show_theme_buttons() # テーマボタンを表示する

def show_theme_buttons():
    for i, btn in enumerate(theme_buttons):
        btn.grid(row=i//3, column=i%3, padx=5, pady=5)

def send_theme_command(command, selected_button):
    send_command(command)
    clear_buttons(hello_buttons)
    show_buttons(hello_buttons)
    selected_button.config(relief=SUNKEN)
    for btn in theme_buttons:
        if btn != selected_button:
            btn.config(state=DISABLED, relief=RAISED)

def send_command(command):
    s.send(command.encode())
    response_label.config(text="Message sent: " + command)

def connect_socket():
    global s
    portNum_client = 11000

    host_name = socket.gethostname()
    ipAddress_client = socket.gethostbyname(host_name)

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((ipAddress_client, portNum_client))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    name = "Cmd"
    init_message = "name;" + name + "\n"
    s.send(init_message.encode())
    connection_status_label.config(text="Connected to " + ipAddress_client)

root = Tk()
root.title("Message Sender")
root.geometry("800x400")

# Connection status label
connection_status_label = Label(root, text="Not Connected")
connection_status_label.pack()

# Reset button
reset_button = Button(root, text="リセット", command=send_reset_command, height=2, width=20)
reset_button.pack()


# Theme buttons
theme_buttons_frame = Frame(root)
theme_buttons_frame.pack()
theme_buttons = [
    Button(theme_buttons_frame, text="将来挑戦したいこと", command=lambda: send_theme_command("sh;theme1\n", theme_buttons[0]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="将来楽しみなこと", command=lambda: send_theme_command("sh;theme2\n", theme_buttons[1]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="今年挑戦したいこと", command=lambda: send_theme_command("sh;theme3\n", theme_buttons[2]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="今年楽しみなこと", command=lambda: send_theme_command("sh;theme4\n", theme_buttons[3]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="ついてないと思った状況", command=lambda: send_theme_command("sh;theme11\n", theme_buttons[4]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="しんどいと思った状況", command=lambda: send_theme_command("sh;theme12\n", theme_buttons[5]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="最近あった面白い出来事", command=lambda: send_theme_command("sh;theme5\n", theme_buttons[6]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="最近頑張っていること", command=lambda: send_theme_command("sh;theme6\n", theme_buttons[7]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="最近の趣味", command=lambda: send_theme_command("sh;theme7\n", theme_buttons[8]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="最近できるようになったこと", command=lambda: send_theme_command("sh;theme8\n", theme_buttons[9]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="挑戦して頑張ったこと", command=lambda: send_theme_command("sh;theme9\n", theme_buttons[10]), height=2, width=20, wraplength=150),
    Button(theme_buttons_frame, text="楽しかった思い出", command=lambda: send_theme_command("sh;theme10\n", theme_buttons[11]), height=2, width=20, wraplength=150)
]

# Hello buttons
hello_buttons_frame = Frame(root)
hello_buttons_frame.pack(pady=20)
hello_buttons = [
    Button(hello_buttons_frame, text="「ストップ」", command=lambda: send_command("sh;stop\n"), height=2, width=20, wraplength=150),
    Button(hello_buttons_frame, text="「会話を続ける」", command=lambda: send_command("sh;again\n"), height=2, width=20, wraplength=150),
    Button(hello_buttons_frame, text="「以上です」", command=lambda: send_command("sh;no_more\n"), height=2, width=20, wraplength=150),
    Button(hello_buttons_frame, text="「話題を悩みに変える」", command=lambda: send_command("sh;change_nayami\n"), height=2, width=20, wraplength=150),
    Button(hello_buttons_frame, text="「こんにちは」", command=lambda: send_command("sh;hello\n"), height=2, width=20, wraplength=150)
]

# Response label
response_label = Label(root, text="")
response_label.pack()

for btn in theme_buttons + hello_buttons:
    btn.pack_forget()

connect_socket()
root.mainloop()




# from tkinter import *
# import socket
# import time
#
# def clear_buttons(buttons):
#     for btn in buttons:
#         btn.pack_forget()
#
# def show_buttons(buttons):
#     for btn in buttons:
#         btn.pack(side=LEFT)
#
# def send_reset_command():
#     send_command("sh;reset\n")
#     clear_buttons(theme_buttons + hello_buttons)
#     for btn in theme_buttons:
#         btn.config(state=NORMAL, relief=RAISED)
#     root.after(500, lambda: show_buttons(theme_buttons))
#
# def send_theme_command(command, selected_button):
#     send_command(command)
#     clear_buttons(hello_buttons)
#     show_buttons(hello_buttons)
#     selected_button.config(relief=SUNKEN)
#     for btn in theme_buttons:
#         if btn != selected_button:
#             btn.config(state=DISABLED, relief=RAISED)
#
# def send_command(command):
#     s.send(command.encode())
#     response_label.config(text="Message sent: " + command)
#
# def connect_socket():
#     global s
#     ipAddress_client = ip_address_entry.get()
#     portNum_client = 11000
#
#     s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#     s.connect((ipAddress_client, portNum_client))
#     s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
#
#     name = "Test"
#     init_message = "name;" + name + "\n"
#     s.send(init_message.encode())
#     connection_status_label.config(text="Connected to " + ipAddress_client)
#
# root = Tk()
# root.title("Message Sender")
# root.geometry("800x400")
#
# # IP Address input
# ip_address_label = Label(root, text="Enter IP Address:")
# ip_address_label.pack()
# ip_address_entry = Entry(root)
# ip_address_entry.pack()
#
# # Connect button
# connect_button = Button(root, text="Connect", command=connect_socket, height=2, width=20)
# connect_button.pack()
#
# # Connection status label
# connection_status_label = Label(root, text="Not Connected")
# connection_status_label.pack()
#
# # Reset button
# reset_button = Button(root, text="リセット", command=send_reset_command, height=2, width=20)
# reset_button.pack()
#
#
# # Theme buttons
# theme_buttons_frame = Frame(root)
# theme_buttons_frame.pack()
# theme_buttons = [
#     Button(theme_buttons_frame, text="これから挑戦したいこと", command=lambda: send_theme_command("sh;theme1\n", theme_buttons[0]), height=2, width=20, wraplength=150),
#     Button(theme_buttons_frame, text="後悔があって再挑戦したいこと", command=lambda: send_theme_command("sh;theme2\n", theme_buttons[1]), height=2, width=20, wraplength=150),
#     Button(theme_buttons_frame, text="これまでの楽しかった思い出", command=lambda: send_theme_command("sh;theme3\n", theme_buttons[2]), height=2, width=20, wraplength=150),
#     Button(theme_buttons_frame, text="ついてないと思った状況", command=lambda: send_theme_command("sh;theme4\n", theme_buttons[3]), height=2, width=20, wraplength=150),
#     Button(theme_buttons_frame, text="しんどいなと思った状況", command=lambda: send_theme_command("sh;theme5\n", theme_buttons[4]), height=2, width=20, wraplength=150)
# ]
#
# # Hello buttons
# hello_buttons_frame = Frame(root)
# hello_buttons_frame.pack(pady=20)
# hello_buttons = [
#     Button(hello_buttons_frame, text="「ストップ」", command=lambda: send_command("sh;stop\n"), height=2, width=20, wraplength=150),
#     Button(hello_buttons_frame, text="「会話を続ける」", command=lambda: send_command("sh;again\n"), height=2, width=20, wraplength=150),
#     Button(hello_buttons_frame, text="「以上です」", command=lambda: send_command("sh;no_more\n"), height=2, width=20, wraplength=150),
#     Button(hello_buttons_frame, text="「話題を悩みに変える」", command=lambda: send_command("sh;change_nayami\n"), height=2, width=20, wraplength=150)
# ]
#
# # Response label
# response_label = Label(root, text="")
# response_label.pack()
#
# root.mainloop()
