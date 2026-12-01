import cv2
import time
import board
import busio
import adafruit_dht
import adafruit_ssd1306
from PIL import Image, ImageDraw, ImageFont
from gpiozero import DigitalInputDevice, OutputDevice

# ============================================================
# GPIO
# ============================================================
PIR_PIN = 17
MQ2_PIN = 27
BUZZER_PIN = 18

pir = DigitalInputDevice(PIR_PIN, pull_up=False)
mq2 = DigitalInputDevice(MQ2_PIN, pull_up=False)

buzzer = OutputDevice(
    BUZZER_PIN,
    active_high=True,
    initial_value=False
)

# ============================================================
# DHT11
# ============================================================
dht = adafruit_dht.DHT11(
    board.D4,
    use_pulseio=False
)

# ============================================================
# OLED
# ============================================================
i2c = busio.I2C(
    board.SCL,
    board.SDA
)

oled = adafruit_ssd1306.SSD1306_I2C(
    128,
    64,
    i2c,
    addr=0x3C
)

oled.fill(0)
oled.show()

image = Image.new("1", (128, 64))
draw = ImageDraw.Draw(image)
font = ImageFont.load_default()

# ============================================================
# FACE / PERSON DETECTION
# ============================================================
CASCADE = (
    "/usr/share/opencv4/haarcascades/"
    "haarcascade_frontalface_default.xml"
)

person_cascade = cv2.CascadeClassifier(CASCADE)

if person_cascade.empty():
    print("ERROR: Cascade file not found")
    raise SystemExit(1)

# ============================================================
# USB CAMERA
# ============================================================
camera = cv2.VideoCapture(
    0,
    cv2.CAP_V4L2
)

if not camera.isOpened():
    print("ERROR: USB camera not found")
    raise SystemExit(1)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ============================================================
# VARIABLES
# ============================================================
temperature = None
humidity = None

last_dht_read = 0
last_oled_update = 0

DHT_INTERVAL = 2
OLED_INTERVAL = 0.5

# ============================================================
# MAIN LOOP
# ============================================================
print("==============================")
print(" JAIL CELL MONITORING")
print("==============================")
print("Press Q to quit")

try:
    while True:
        # ----------------------------------------------------
        # CAMERA
        # ----------------------------------------------------
        ret, frame = camera.read()

        if not ret:
            print("Camera error")
            break

        frame = cv2.resize(frame, (640, 480))

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.equalizeHist(gray)

        persons = person_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(40, 40)
        )

        if len(persons) > 0:
            person_status = "YES"

            for (x, y, w, h) in persons:
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Person",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )
        else:
            person_status = "NO"

        # ----------------------------------------------------
        # PIR
        # ----------------------------------------------------
        if pir.is_active:
            pir_status = "YES"
        else:
            pir_status = "NO"

        # ----------------------------------------------------
        # MQ-2 SMOKE / GAS
        # Most MQ-2 modules with digital output are active LOW.
        # ----------------------------------------------------
        smoke_detected = (mq2.value == 0)

        if smoke_detected:
            smoke_status = "YES"
            buzzer.on()
        else:
            smoke_status = "NO"
            buzzer.off()

        # ----------------------------------------------------
        # DHT11
        # ----------------------------------------------------
        current_time = time.monotonic()

        if current_time - last_dht_read >= DHT_INTERVAL:
            try:
                temp = dht.temperature
                hum = dht.humidity

                if (
                    temp is not None
                    and hum is not None
                    and 0 <= temp <= 60
                    and 0 <= hum <= 100
                ):
                    temperature = temp
                    humidity = hum

            except RuntimeError:
                # Ignore occasional DHT11 read errors.
                pass
            except Exception as error:
                print("\nDHT11 error:", error)

            last_dht_read = current_time

        # ----------------------------------------------------
        # OLED
        # ----------------------------------------------------
        if current_time - last_oled_update >= OLED_INTERVAL:
            # Clear OLED
            draw.rectangle(
                (0, 0, 127, 63),
                fill=0
            )

            # Title
            draw.text(
                (10, 0),
                "JAIL CELL MONITOR",
                font=font,
                fill=255
            )

            # Separator
            draw.line(
                (0, 11, 127, 11),
                fill=255
            )

            # TEMPERATURE
            if temperature is not None:
                draw.text(
                    (0, 15),
                    f"Temp : {temperature:.1f} C",
                    font=font,
                    fill=255
                )
            else:
                draw.text(
                    (0, 15),
                    "Temp : -- C",
                    font=font,
                    fill=255
                )

            # HUMIDITY
            if humidity is not None:
                draw.text(
                    (0, 26),
                    f"Hum  : {humidity:.0f} %",
                    font=font,
                    fill=255
                )
            else:
                draw.text(
                    (0, 26),
                    "Hum  : -- %",
                    font=font,
                    fill=255
                )

            # PIR
            draw.text(
                (0, 37),
                f"PIR  : {pir_status}",
                font=font,
                fill=255
            )

            # SMOKE
            draw.text(
                (65, 37),
                f"Smoke:{smoke_status}",
                font=font,
                fill=255
            )

            # PERSON
            draw.text(
                (0, 49),
                f"Person: {person_status}",
                font=font,
                fill=255
            )

            oled.image(image)
            oled.show()

            last_oled_update = current_time

        # ----------------------------------------------------
        # CAMERA WINDOW STATUS
        # ----------------------------------------------------
        cv2.putText(
            frame,
            "Person: " + person_status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Smoke: " + smoke_status,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255) if smoke_detected else (0, 255, 0),
            2
        )

        cv2.imshow(
            "Jail Cell Monitoring",
            frame
        )

        # ----------------------------------------------------
        # QUIT
        # ----------------------------------------------------
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    buzzer.off()
    camera.release()
    cv2.destroyAllWindows()
    oled.fill(0)
    oled.show()
    dht.exit()
    pir.close()
    mq2.close()
    buzzer.close()
    print("\nMonitoring stopped.")
