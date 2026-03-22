import serial

port = 'COM8' # Example port
baudrate = 115200

try:
    # Attempt to open the serial port or perform an operation
    ser = serial.Serial(port, baudrate, timeout=1)
    print(f"Successfully opened {ser.name}")
    # ... further operations like ser.write() or ser.read() ...

except serial.SerialException as e:
    # This block executes if a SerialException occurs
    print(f"Error opening/communicating with serial port '{port}': {e}")
    # You might log the error, exit the function (return), or attempt recovery
    # For example, you might return to prevent an UnboundLocalError later
    # return

except Exception as e_general:
    # Catch other unexpected, non-serial related errors
    print(f"An unexpected error occurred: {e_general}")

finally:
    # This block runs regardless of whether an exception occurred
    if 'ser' in locals() and ser.is_open:
        ser.close()
        print("Serial port closed")
