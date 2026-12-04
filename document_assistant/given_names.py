"""Common given names in the app's nine languages, for masking a name alone.

The two NER models miss single given names, above all at the start of a
sentence in another language than German: "Emre elektrik faturasını ödedi"
or "Дмитрий хочет расторгнуть договор". A list finds them every time.

Left out on purpose: names that are also everyday words in one of the nine
languages, because the word would be masked in ordinary text. "Can" (and
"can" in English), "Deniz" (sea), "Umut" (hope), "Rosa", "Linda" (pretty),
"Pierre" (stone), "Claire" (clear), "Chiara", "Vera", "Will", "Bill",
"Mark", "Grace", "Max" ("Max. 200 EUR"), "Jan" ("Jan. 2027"), "Kai" (quay),
"Ernst", "Frank", "Вера", "Надежда", "Роман", "نور" (light), "أمل" (hope),
"علي" ("on me"), "حسن" (good), "عمر" (age), and the like. The NER models
still find those names in a full name or after a title.

The list is deliberately not exhaustive: it covers the most common names.
A given name that is in neither the list, the account's own letters, nor
the models' findings can still reach the AI model unmasked.
"""

import re

_NAMES = """
# German
Laura Thomas Jonas Lukas Leon Lea Lena Mia Hannah Hanna Sophie Sophia Marie
Maria Paul Felix Ben Elias Finn Noah Luis Louis Emil Anton Theo Moritz Niklas
Nico Tim Tom Jana Julia Johanna Katharina Anna Sarah Sara Lisa Nina Mira
Daniel Stefan Stephan Michael Andreas Peter Klaus Jürgen Uwe Dieter Wolfgang
Günter Günther Helmut Ursula Monika Sabine Petra Andrea Claudia Birgit
Susanne Martina Heike Karin Brigitte Renate Gabriele Christine Elke Gisela
Ingrid Erika Helga Manfred Gerhard Horst Werner Bernd Ralf Markus Marcus
Matthias Martin Christian Sebastian Tobias Florian Philipp Alexander
Maximilian Jakob Jacob Simon Fabian Dennis Kevin Marcel Patrick Sven Jens
Lars Nils Ole Emilia Clara Klara Charlotte Greta Ida Frieda Mathilda Luisa
Paula Amelie Leonie Marlene Ella Lina Pia Jule Merle Svenja Melanie Nicole
Stefanie Jessica Jennifer Christina Sandra Anja Silke Kerstin Tanja Bettina
Daniela Simone Katrin Doris Hildegard Gertrud Elisabeth Margarete Heinz Karl
Otto Fritz Hans Josef Franz Rudolf Jonathan David Julian Lennard Lennart
Henry Henri Oskar Oscar Carl Mats Jannik Leonard Konstantin Benedikt
Valentin Vincent Johannes Joachim Reinhard Detlef Holger Torsten Thorsten
Dirk Volker Rainer Norbert Hartmut Annette Ulrike Cornelia Angelika
Barbara Beate Bärbel Dagmar Gudrun Irmgard Marianne Regina Rita Waltraud
Hedwig Annika Carina Janina Vanessa Jasmin Yvonne Michelle Mira Lotta Emma
Ina Maren Wiebke Imke Frauke Hauke Malte Jörg Knut Rolf Ulf Kurt Erwin
Gustav Hermann Wilhelm Friedrich Heinrich Ludwig Albert Bernhard Georg
Jochen Achim Axel Carsten Kirsten Gerda Hilde Lieselotte Ilse Inge Edith
Nadine Natalie Nathalie Isabel Isabell Isabelle Johann Konrad Lothar Mathias
Ingo Olaf Roland Siegfried Ulrich Walter Willi Yannick Zoe Ronja Mila Lia
Ayla Elif Emir Mustafa

# English
John James Robert Michael William Richard Joseph Charles Christopher Matthew
Anthony Donald Steven Andrew Kenneth Joshua Kevin Brian George Edward Ronald
Timothy Jason Jeffrey Ryan Gary Nicholas Eric Stephen Larry Justin Scott
Brandon Benjamin Samuel Gregory Patrick Alexander Jonathan Dennis Tyler Aaron
Henry Douglas Peter Kyle Walter Ethan Jeremy Harold Keith Christian Roger
Noah Gerald Carl Terry Sean Austin Arthur Lawrence Jesse Dylan Bryan Joe
Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen
Nancy Lisa Betty Margaret Sandra Ashley Kimberly Emily Donna Michelle Dorothy
Carol Amanda Melissa Deborah Stephanie Rebecca Sharon Laura Cynthia Kathleen
Amy Shirley Angela Helen Anna Brenda Pamela Nicole Emma Samantha Katherine
Christine Debra Rachel Catherine Carolyn Janet Heather Maria Diane Julie
Joyce Victoria Kelly Christina Lauren Joan Evelyn Olivia Judith Megan
Cheryl Martha Andrea Frances Hannah Jacqueline Ann Gloria Jean Kathryn
Alice Teresa Sara Janice Doris Madison Julia Abigail Sophia Isabella Mia
Charlotte Amelia Harper Ella Chloe Zoe Oliver Jack Harry Charlie Thomas
Oscar Alfie Leo Freddie Archie Theodore Isla Poppy Freya Florence Evie Ava

# Turkish
Mehmet Ahmet Mustafa Ali Hüseyin Hasan İbrahim Ismail İsmail Osman Yusuf
Murat Ömer Ramazan Halil Süleyman Abdullah Mahmut Emre Burak Serkan Hakan
Kemal Cem Onur Tolga Volkan Oğuz Tuncay Erkan Gökhan Kaan Berk Arda Efe
Yiğit Eren Kerem Selim Sinan Taner Tarık Fatih Ercan Orhan Recep Levent
Fatma Ayşe Emine Hatice Zeynep Elif Meryem Şerife Zehra Sultan Hanife Merve
Esra Özlem Büşra Tuğba Gamze Ebru Sibel Derya Hülya Elçin Selin Ece Defne
Ceren Gizem Pınar Seda İrem Melike Aslı Burcu Dilek Filiz Gülay Nurcan Songül
Yasemin Zeliha Sevgi Feride Halime Hacer Cemile Nermin Kübra Rabia Hilal

# Spanish
José Juan Antonio Manuel Francisco David Javier Daniel Carlos Miguel
Alejandro Rafael Pedro Pablo Sergio Fernando Jorge Alberto Luis Álvaro
Diego Adrián Raúl Enrique Ramón Vicente Andrés Joaquín Santiago Eduardo
Ignacio Gonzalo Rubén Óscar Iván Mateo Hugo Martín Lucas Leo Marcos Nicolás
María Carmen Ana Isabel Laura Cristina Marta Lucía Elena Sara Paula Raquel
Beatriz Patricia Silvia Julia Irene Andrea Rocío Nuria Alba Claudia Sofía
Valeria Daniela Martina Carla Noelia Alicia Inmaculada Montserrat Teresa
Francisca Antonia Josefa Concepción Manuela Ximena Camila Valentina Gabriela

# Italian
Giuseppe Giovanni Antonio Mario Luigi Francesco Angelo Vincenzo Pietro
Salvatore Carlo Franco Domenico Bruno Paolo Michele Giorgio Aldo Sergio
Luciano Alessandro Lorenzo Matteo Leonardo Riccardo Tommaso Edoardo Federico
Gabriele Davide Simone Stefano Massimo Roberto Fabio Marco Andrea Emanuele
Giulia Francesca Sofia Aurora Alice Ginevra Beatrice Martina Giorgia Elisa
Anna Rossella Paola Giovanna Lucia Barbara Alessandra Silvia Valentina
Federica Elena Sara Laura Roberta Cristina Antonella Daniela Patrizia
Raffaella Teresa Caterina Giuseppina Concetta Carmela

# French
Jean Michel Philippe Alain Patrick Nicolas Christophe Pierre-Yves Daniel
Bernard Éric Eric Laurent Frédéric Stéphane Julien Sébastien David Olivier
Thierry Pascal Guillaume Mathieu Matthieu Antoine Romain Maxime Thomas Hugo
Lucas Louis Gabriel Arthur Jules Raphaël Adam Théo Nathan Mathis Baptiste
Marie Nathalie Isabelle Sylvie Catherine Martine Christine Françoise Valérie
Sandrine Stéphanie Véronique Sophie Céline Chantal Patricia Anne Brigitte
Julie Camille Manon Léa Chloé Emma Inès Jade Louise Zoé Lucie Mathilde
Océane Pauline Émilie Aurélie Élodie Mélanie Laetitia Margaux Clémence
Amandine Juliette Agathe Capucine Anaïs Noémie Hélène Monique Josette

# Polish
Piotr Krzysztof Andrzej Tomasz Paweł Michał Marcin Jakub Grzegorz Adam
Łukasz Mateusz Wojciech Mariusz Dariusz Rafał Zbigniew Ryszard Kamil Jacek
Maciej Marek Sławomir Szymon Bartosz Damian Przemysław Sebastian Dawid Artur
Agnieszka Katarzyna Małgorzata Joanna Barbara Ewa Krystyna Elżbieta Zofia
Monika Magdalena Aleksandra Natalia Karolina Justyna Beata Dorota Jolanta
Halina Danuta Irena Grażyna Iwona Wiktoria Weronika Julia Maja Zuzanna
Oliwia Kinga Patrycja Sylwia Renata Bożena Urszula Wanda Jadwiga Teresa

# Russian
Александр Сергей Дмитрий Андрей Алексей Максим Евгений Иван Михаил Николай
Владимир Артём Артем Павел Денис Константин Олег Виктор Юрий Игорь Илья
Кирилл Антон Василий Григорий Борис Фёдор Федор Пётр Петр Тимур Руслан
Анна Мария Елена Ольга Наталья Татьяна Ирина Екатерина Светлана Юлия
Анастасия Марина Людмила Галина Дарья Ксения Алина Полина Валентина Евгения
Виктория Александра Софья Оксана Лариса Тамара Нина Зоя Елизавета Яна

# Arabic, in Arabic script
محمد أحمد محمود مصطفى إبراهيم يوسف خالد عبدالله حسين طارق عماد وليد
فيصل ماجد نبيل هشام ياسر زياد سامي رامي عادل مراد بلال حمزة إسماعيل سليمان
فاطمة عائشة مريم زينب سارة ليلى خديجة سلمى رنا دينا لينا رهف شيماء نادية
هبة سعاد سميرة لبنى ريم آية إيمان حنان غادة منيرة

# Arabic names in Latin letters
Muhammad Mohammed Mohamed Mohammad Ahmad Ahmed Mahmoud Mahmud Mustafa Ibrahim
Youssef Yusuf Khaled Khalid Abdullah Hussein Hussain Tarek Tariq Walid Faisal
Majid Nabil Hisham Yasser Ziad Sami Rami Adel Bilal Hamza Ismail Suleiman
Fatima Aisha Maryam Mariam Zainab Zeinab Layla Leila Khadija Salma Rana Dina
Lina Nadia Heba Samira Reem Aya Iman Hanan Ghada Yasmin Yasmina
"""

# Names that are also everyday words in one of the nine languages, and would
# be masked in ordinary text, above all at the start of a sentence: "Ben"
# (Turkish "I"), "Ella" (Spanish "she"), "Mia" (Italian "my"), "Donna"
# (Italian "woman"), "Adel" (German "nobility"), "Rana" (Spanish "frog").
AMBIGUOUS = frozenset(
    word.casefold()
    for word in ["Ben", "Ella", "Mia", "Leo", "Alba", "Isla", "Rana", "Adel", "Gloria", "Donna", "Linda", "Regina", "Jasmin", "Austin", "Madison", "Harper", "Florence", "Poppy", "Jade", "Santiago", "Ginevra", "Sultan", "Emir", "Concepción", "Inmaculada", "Clémence", "Pascal", "Franco", "Bruno", "Angelo", "Aurora", "Massimo", "Salvatore", "Rabia", "Sevgi", "Hilal", "Derya", "Onur", "Volkan", "Berk", "Yiğit", "Ramazan", "Recep", "Özlem", "Gamze", "Ebru", "Hülya", "Gizem", "Seda", "Aslı", "Dilek", "Filiz", "Yasemin", "Hacer", "نبيل", "سامي", "عادل", "مراد", "هبة", "آية", "إيمان", "حنان", "منيرة"]  # noqa: E501
)

GIVEN_NAMES = frozenset(
    name.casefold()
    for line in _NAMES.splitlines()
    if not line.startswith("#")
    for name in line.split()
) - AMBIGUOUS

# A word, with the letters of all nine languages; hyphens split words.
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def given_name_spans(text: str) -> list[tuple[int, int]]:
    """Where a listed given name stands in text as a whole word.

    In scripts with capitals the name must be capitalized. A word joined to
    another by a hyphen ("Paul-Ehrlich-Straße", "Hans-Böckler-Platz") is
    part of a street or a compound, not a person, and is left alone.
    """
    spans = []
    for match in _WORD.finditer(text):
        word = match.group(0)
        if word.casefold() not in GIVEN_NAMES:
            continue
        first = word[0]
        if first.lower() != first.upper() and not first.isupper():
            continue
        start, end = match.span()
        if (start > 0 and text[start - 1] == "-") or (end < len(text) and text[end] == "-"):
            continue
        spans.append((start, end))
    return spans
