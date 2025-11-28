import socket
import time

class SotaSocket:
    def __init__(self, host='localhost', port=11000, bot_name="GPT"):
        self.host = socket.gethostbyname(socket.gethostname()) if host == 'localhost' else host
        self.port = port
        self.bot_name = bot_name
        self.socket = None
        self.buffer = ""

    def connect(self):
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.host, self.port))
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            
            # Register the bot with the server
            #init_message = send mes
            #id;action;data itself.
            init_message = f"name;{self.bot_name}\n"
            self.socket.sendall(init_message.encode('utf-8'))
            print(f"Successfully connected to Sota server at {self.host}:{self.port} as '{self.bot_name}'")
            return True
        except socket.error as e:
            print(f"Failed to connect to Sota server: {e}")
            self.socket = None
            return False

    def send_command(self, command):
        if self.socket:
            try:
                # Make sure the command ends with a newline
                if not command.endswith('\n'):
                    command += '\n'
                self.socket.sendall(command.encode('utf-8'))
            except socket.error as e:
                print(f"Failed to send command: {e}")
        else:
            print("Not connected to Sota server.")

    def receive_message_buffer(self, buffer_size=1024, delimiter="GPTCmd", reset_delimiter="GPTReset"):
        """
        Receives and buffers data from the socket until a delimiter is found.
        Handles reset signals to clear the buffer if needed.
        """
        if not self.socket:
            return None

        while True:
            # Check if we already have a complete message in the buffer
            if delimiter in self.buffer:
                # Return the message part before the delimiter and keep the rest
                message, self.buffer = self.buffer.split(delimiter, 1)
                
                # If the message contains a reset delimiter, we should only keep the part after the last reset
                if reset_delimiter in message:
                    print("Reset signal found in message. Cleared previous data.")
                    message = message.split(reset_delimiter)[-1]
                
                return message
            
            # Check for reset signal in the buffer (if no delimiter yet)
            if reset_delimiter in self.buffer:
                # Clear everything up to the reset signal
                _, self.buffer = self.buffer.split(reset_delimiter, 1)
                print("Received reset signal. Buffer cleared.")
                continue

            try:
                data = self.socket.recv(buffer_size).decode("utf-8")
                if not data:
                    # Connection closed by server
                    print("Connection closed by the server.")
                    self.socket = None
                    return None
                
                print(f"DEBUG Recv: {repr(data)}") # Show exactly what we get
                self.buffer += data

                # Fallback: If we see a newline and have content, treat it as a message
                # This helps if 'GPTCmd' is missing or delayed
                if "\n" in self.buffer and "result:" in self.buffer and delimiter not in self.buffer:
                    print("DEBUG: Found newline in 'result:' message. treating as complete.")
                    self.buffer += delimiter # Artificially add delimiter to trigger processing


            except socket.error as e:
                print(f"Failed to receive message: {e}")
                self.socket = None
                return None

    def close(self):
        if self.socket:
            self.socket.close()
            self.socket = None
            print("Connection to Sota server closed.")
