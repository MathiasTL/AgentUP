"""Genera data/base_conocimiento.pdf, la base de conocimiento de NovaDesk."""
from pathlib import Path

from fpdf import FPDF

SECTIONS = [
    ("Guía de la base de conocimiento de NovaDesk", ""),
    ("1. Primeros pasos", (
        "Para crear una cuenta en NovaDesk visita el sitio y regístrate con tu "
        "correo corporativo. Todos los planes incluyen una prueba gratuita de "
        "14 días sin tarjeta de crédito. Durante el onboarding el asistente te "
        "guía para conectar tu primer buzón de correo y crear tu primer ticket."
    )),
    ("2. Gestión de tickets", (
        "Cada correo entrante se convierte en un ticket con estado Abierto, "
        "En progreso, En espera o Resuelto. Los tickets pueden asignarse a "
        "agentes, etiquetarse y priorizarse (Baja, Media, Alta, Urgente). Los "
        "tickets resueltos se cierran automáticamente tras 7 días sin respuesta "
        "del cliente."
    )),
    ("3. Chat en vivo", (
        "El chat en vivo está disponible en los planes Pro y Enterprise. Se "
        "instala pegando un fragmento de JavaScript en el sitio web. Las "
        "conversaciones de chat no atendidas en 5 minutos se convierten "
        "automáticamente en tickets de correo."
    )),
    ("4. Automatizaciones", (
        "Las automatizaciones (plan Pro en adelante) permiten reglas del tipo "
        "'si el asunto contiene factura, asignar al equipo de facturación'. "
        "Cada cuenta Pro admite hasta 20 reglas activas; Enterprise no tiene "
        "límite."
    )),
    ("5. Informes", (
        "Los informes básicos (todos los planes) muestran volumen de tickets y "
        "tiempo medio de primera respuesta. Los informes avanzados (Pro y "
        "Enterprise) agregan satisfacción del cliente (CSAT), rendimiento por "
        "agente y exportación programada por correo."
    )),
    ("6. Seguridad y disponibilidad", (
        "NovaDesk cifra los datos en reposo y en tránsito. El plan Enterprise "
        "incluye inicio de sesión único (SSO/SAML), auditoría de accesos y un "
        "SLA de disponibilidad del 99,9 %. Las copias de seguridad se realizan "
        "cada 24 horas y se retienen por 30 días."
    )),
    ("7. Límites por plan", (
        "Starter: 3 usuarios y 5 GB de almacenamiento. Pro: 20 usuarios y "
        "50 GB. Enterprise: usuarios ilimitados y 500 GB. El almacenamiento "
        "cuenta los archivos adjuntos de los tickets."
    )),
]


def main() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    title, _ = SECTIONS[0]
    pdf.set_font("helvetica", style="B", size=16)
    pdf.multi_cell(0, 10, title)
    pdf.ln(4)
    for heading, body in SECTIONS[1:]:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("helvetica", style="B", size=12)
        pdf.multi_cell(0, 8, heading)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("helvetica", size=11)
        pdf.multi_cell(0, 6, body)
        pdf.ln(3)
    out = Path(__file__).resolve().parent.parent / "data" / "base_conocimiento.pdf"
    pdf.output(str(out))
    print(f"PDF generado en {out}")


if __name__ == "__main__":
    main()
