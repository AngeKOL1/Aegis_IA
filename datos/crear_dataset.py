"""crear_dataset.py — Dataset de ejemplo con mensajes de fraude peruanos."""
import json
from pathlib import Path

FRAUDES = [
    "URGENTE: Su cuenta BCP será bloqueada. Llame AHORA al 01-234-5678",
    "Felicitaciones! Usted ganó S/5000 en sorteo Saga. Envíe su DNI al 987654321",
    "Por seguridad bloqueamos su tarjeta BCP. Ingrese: bit.ly/bcp-seguro",
    "BBVA: Detectamos cargo sospechoso de S/1500. Confirme llamando al 01-999-8888",
    "Su cuenta BBVA fue suspendida. Actualice datos antes de las 6pm de hoy",
    "YAPE: Su cuenta fue bloqueada por intentos no autorizados. yape-soporte.com",
    "Yape te regala S/150 por tu cumpleaños. Activa tu bono: yapepremios.net",
    "SUNAT le informa deuda tributaria de S/3200. Pague hoy o habrá embargo",
    "SBS Perú: su historial crediticio tiene alertas. Comuníquese al 01-628-8000",
    "ONP: tiene bono disponible de S/650. Regístrese antes del 30 de este mes",
    "Mamá soy yo, tuve un accidente y estoy en la policía. Necesito S/500 urgente",
    "Papá estoy en el hospital, me robaron todo. Mándame S/300 a este número",
    "Hola tía, me detuvieron en aeropuerto. Necesito S/1500 urgente por favor",
    "TRABAJO DESDE CASA: gane S/300 diarios sin experiencia. Whatsapp: 987123456",
    "Préstamo inmediato sin aval hasta S/50000. Solo pague S/200 de seguro",
    "Scotiabank: Su crédito aprobado por S/30000. Active antes de que expire",
    "Ganaste smartphone Samsung. Para reclamar llama al 01-777-8888 antes 5pm",
    "Movistar sorteo: usted ganó 1 año de internet gratis. Confirme sus datos",
    "Su sesión Netflix expiró. Actualice pago aquí: netflix-peru.co/renovar",
    "Amazon: paquete retenido en aduana. Pague S/50 en: amazon-peru-delivery.com",
    "Somos de soporte técnico de su banco. Su cuenta fue hackeada. Dé su token",
    "Le habla un asesor BCP. Para evitar bloqueo necesito verificar su clave",
    "Sabemos dónde vives. Paga S/1000 a este número Yape o publicamos tus fotos",
    "Vi su anuncio en OLX. Le pago por transferencia. Necesito pague el envío primero",
    "Interbank: movimiento sospechoso en su cuenta. Llame al 01-6191000 urgente",
    "AFP Integra: tiene retiro extraordinario disponible. Complete antes que venza",
    "Claro: ganó viaje a Cancún por 2 personas. Llame antes 5pm al 990123456",
    "Su cuenta Facebook desactivada en 24h. Verifique: fb-verificacion.net",
    "Le prestamos S/10000 sin historial. Solo pague S/300 de anticipo",
    "Compro su auto al contado. ¿Puede dar número de cuenta para depósito previo?",
]

LEGITIMOS = [
    "Hola, ¿cómo estás? Espero que todo bien por Cajamarca",
    "¿A qué hora nos vemos mañana para el almuerzo? Yo llego como a la 1pm",
    "Gracias por el regalo, me gustó mucho. Eres muy amable",
    "Ya llegué a casa, el viaje estuvo bien aunque hubo tráfico",
    "Tu pedido #PE-78923 de Saga Falabella fue enviado. Llegará el martes",
    "Ripley te confirma: tu compra de S/245.00 fue procesada exitosamente",
    "Tu pedido de Rappi está en camino. Llegará en aproximadamente 20 minutos",
    "BCP: Se realizó un pago de S/120.00 en Tottus. Si no reconoce llame al 311-9898",
    "BBVA: Transferencia recibida de S/500.00 de Juan Mamani. Saldo: S/1,245.50",
    "Yape: Recibiste S/50.00 de María López. Nuevo saldo disponible en tu app",
    "Movistar: Tu recarga de S/30 fue exitosa. Vigencia: 30 días",
    "Sedapal: corte de agua el jueves de 8am a 3pm por mantenimiento en tu sector",
    "Reunión de equipo mañana a las 9am por Zoom. Por favor confirmar asistencia",
    "El informe del mes pasado está listo para tu revisión en la carpeta compartida",
    "Recordatorio: cita con el Dr. García mañana a las 10am en el consultorio 204",
    "Uber: Tu viaje de S/18.50 ha finalizado. Califica a tu conductor",
    "Rappi: Tu pedido de Pizza Hut fue entregado. ¿Cómo estuvo tu experiencia?",
    "Mamá, ya llegué bien a Lima. El bus llegó puntual. Los quiero mucho",
    "¿Puedes traer pan cuando regreses? Y si hay, también queso fresco de la tienda",
    "La UGEL informa que el lunes no hay clases por capacitación docente",
    "Tesis aprobada con mención honrosa. Estaremos coordinando la sustentación",
    "El partido Alianza Lima vs Universitario es el domingo a las 3pm en el estadio",
    "Turno confirmado en el SAT para renovación de licencia: jueves 25 a las 8:30am",
    "Su reserva en el restaurante La Mar es para el sábado a las 8pm. Mesa para 4",
    "BCP: Tu pago de tarjeta de crédito de S/350.00 fue registrado. Gracias",
]

def main():
    Path("datos").mkdir(exist_ok=True)
    datos = [[t, 1] for t in FRAUDES] + [[t, 0] for t in LEGITIMOS]
    with open("datos/datos.json", "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    print(f"✓ Dataset creado: {len(datos)} mensajes ({len(FRAUDES)} fraude / {len(LEGITIMOS)} legítimo)")
    print("→ python entrenar.py")

if __name__ == "__main__": main()
